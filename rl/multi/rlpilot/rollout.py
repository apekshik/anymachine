"""Record scripted rollouts with a trained policy: joint angles and hull pose per frame, the simulator's contact forces
per foot (every physics step), a physical summary, plus a simulator preview.

A rollout in the config:  name: {seconds: 10, cmd: [vx, vy, wz]}                       constant command
                          name: {seconds: 8, schedule: [[0, [3, 0, 0]], [3, [0, 0, 0]]]}  command changes at those times (s)
                          optional  lead: {seconds: 4, cmd: [3, 0, 0]}   run-up before recording starts (default: 1 s standing)
                          optional  push: {at: 2.0, impulse: [0, 12000, 0], seconds: 0.2}
"""
import os, json, copy
import numpy as np
import torch
from .env import WalkerEnv


def _cmd_at(spec, t):
    if 'schedule' in spec:
        c = spec['schedule'][0][1]
        for ts, cs in spec['schedule']:
            if t >= ts - 1e-9:
                c = cs
        return c
    return spec['cmd']


def contact_forces(m, mu, qpos, qvel, ctrl, xfrc, foot_geoms, hull_body=1):
    """Replay recorded states on the CPU model and read the contact solver: force on each foot (world, N) and the
    summed normal force on anything else that touches the ground. qpos (T, nq) etc. Returns (T, F, 3), (T,)."""
    import mujoco
    m = copy.copy(m); m.geom_friction[:, 0] = mu
    d = mujoco.MjData(m)
    T = len(qpos); F = len(foot_geoms)
    out = np.zeros((T, F, 3)); other = np.zeros(T); cop = np.full((T, 2), np.nan)
    idx = {g: i for i, g in enumerate(foot_geoms)}
    f6 = np.zeros(6)
    for t in range(T):
        d.qpos[:] = qpos[t]; d.qvel[:] = qvel[t]; d.ctrl[:] = ctrl[t]; d.xfrc_applied[hull_body, :3] = xfrc[t]
        mujoco.mj_forward(m, d)
        mom = np.zeros(2); fzs = 0.0
        for k in range(d.ncon):
            c = d.contact[k]
            mujoco.mj_contactForce(m, d, k, f6)
            fw = c.frame.reshape(3, 3).T @ f6[:3]                      # force on geom2 from geom1, world
            if c.geom2 in idx:
                out[t, idx[c.geom2]] += fw; mom += abs(fw[2]) * c.pos[:2]; fzs += abs(fw[2])
            elif c.geom1 in idx:
                out[t, idx[c.geom1]] -= fw; mom += abs(fw[2]) * c.pos[:2]; fzs += abs(fw[2])
            else:
                other[t] += abs(f6[0])
        if fzs > 0:
            cop[t] = mom / fzs                                         # centre of pressure of the feet
    return out, other, cop


def poly_margin(p, pts, mask, K=360):
    """numpy twin of env.hull_margin with fine directions: signed distance of p (T,2) to the hull of pts (T,P,2)[mask]."""
    a = np.arange(K) * 2 * np.pi / K
    dirs = np.stack([np.cos(a), np.sin(a)], 1)
    proj = np.where(mask[:, :, None], pts @ dirs.T, -1e6)
    m = (proj.max(1) - p @ dirs.T).min(1)
    return np.where(mask.any(1), m, -1.0)


def record(model_path, cfg, ac, out_dir, device='cuda:0', fps=24, video=True, seed=123):
    import mujoco
    os.makedirs(out_dir, exist_ok=True)
    sc = cfg['rollouts']; names = list(sc)
    env = WalkerEnv(model_path, cfg, len(names), device=device, seed=seed)
    env.eval_mode = True; env.cmd_scale = 1.0
    N = env.N; m = env.mjm
    mu = float(np.mean(cfg['randomise']['friction']))
    env.qpos[:] = env.q0.repeat(N, 1); env.qvel[:] = 0; env.ctrl[:] = env.stand_ctrl; env.target[:] = env.stand_ctrl
    env.friction[:, :, 0] = mu
    start_phase = float(cfg.get('rollout_start_phase', 0.9))        # 0.9: all feet down for the first tenth of a crawl cycle
    env.phase[:] = start_phase; env.t[:] = 0
    env.foot_prev[:] = float('nan'); env.push_left[:] = 0; env.push_f[:] = 0
    env.max_len = 10 ** 9
    env._refresh()
    T_ = lambda v: torch.tensor(v, dtype=torch.float32, device=env.device)
    lead = [sc[n].get('lead', dict(seconds=float(cfg.get('rollout_lead_in', 1.0)), cmd=[0.0, 0.0, 0.0])) for n in names]
    stand_first = float(cfg.get('rollout_lead_in', 1.0))
    lead_steps = [int(round(l['seconds'] / env.dt)) for l in lead]
    total_lead = max(max(lead_steps), int(round(stand_first / env.dt)))
    obs = env.obs()
    for t in range(total_lead):                                      # stand, then each clip's run-up (not recorded)
        for i in range(N):
            on = t >= total_lead - lead_steps[i]
            env.cmd[i] = T_(lead[i]['cmd']) if on else 0.0
        with torch.no_grad():
            obs, _, _, _ = env.step(ac.act_mean(obs))
        still = env.cmd.abs().sum(1) == 0
        env.phase[still] = start_phase
    steps = [int(round(sc[n]['seconds'] / env.dt)) for n in names]
    every = int(round(1.0 / (fps * env.dt)))
    assert abs(every * env.dt * fps - 1.0) < 1e-3, 'control rate must be a multiple of the frame rate'
    keys = ('qpos', 'contact', 'com', 'feet', 'margin', 'torque', 'swing', 'cmd_t', 'ndown', 'corners', 'zmp', 'zmp_margin', 'sched_margin', 'sole_gap')
    slip_d = {n: np.zeros(env.F) for n in names}; plant_t = {n: np.zeros(env.F) for n in names}    # m slid and s planted, per foot (control rate)
    slip_pk = {n: 0.0 for n in names}
    rec = {n: {k: [] for k in keys} for n in names}
    hf = {n: dict(q=[], v=[], c=[], tau=[], x=[]) for n in names}   # every physics step
    fell = {n: None for n in names}
    for i, n in enumerate(names):
        env.cmd[i] = T_(_cmd_at(sc[n], 0.0))
    obs = env.obs()
    cur = [0]

    def grab(k):
        q, v, c, tau, x = env.qpos.cpu().numpy(), env.qvel.cpu().numpy(), env.ctrl.cpu().numpy(), env.act_force.cpu().numpy(), env.xfrc[:, 1, :3].cpu().numpy()
        for i, n in enumerate(names):
            if cur[0] < steps[i] and fell[n] is None:
                h = hf[n]; h['q'].append(q[i].copy()); h['v'].append(v[i].copy()); h['c'].append(c[i].copy()); h['tau'].append(tau[i].copy()); h['x'].append(x[i].copy())

    for t in range(max(steps)):
        cur[0] = t
        for i, n in enumerate(names):
            env.cmd[i] = T_(_cmd_at(sc[n], t * env.dt))
            p = sc[n].get('push')
            if p:
                on = p['at'] <= t * env.dt < p['at'] + p['seconds']
                env.push_left[i] = 1.0 if on else 0.0
                imp = p['impulse'] if 'impulse' in p else [v * env.total_mass for v in p['dv']]     # dv: m/s of hull speed change
                env.push_f[i] = torch.tensor(imp, dtype=torch.float32, device=env.device) / p['seconds']
        with torch.no_grad():
            act = ac.act_mean(obs)
        obs, rew, done, ex = env.step(act, substep_cb=grab)
        st = ex['stats']
        for i, n in enumerate(names):
            if t >= steps[i] or fell[n] is not None:
                continue
            if not done[i]:
                sv = st['slip_v'][i].cpu().numpy(); ct = st['contact'][i].cpu().numpy()
                slip_d[n] += sv * ct * env.dt; plant_t[n] += ct * env.dt; slip_pk[n] = max(slip_pk[n], float((sv * ct).max()))
            if done[i]:
                fell[n] = round((t + 1) * env.dt, 3)
                hf[n] = {k: v[:len(v) - env.substeps] for k, v in hf[n].items()}       # the step that ended in the reset
                continue
            if (t + 1) % every == 0:
                r = rec[n]
                r['qpos'].append(env.qpos[i].cpu().numpy().copy()); r['contact'].append(st['contact'][i].cpu().numpy().copy())
                r['com'].append(st['com'][i].cpu().numpy().copy()); r['feet'].append(st['feet'][i].cpu().numpy().copy())
                r['margin'].append(float(st['margin'][i])); r['torque'].append((env.act_force[i] / env.tau_lim).cpu().numpy().copy())
                r['swing'].append(st['swing'][i].cpu().numpy().copy()); r['cmd_t'].append(env.cmd[i].cpu().numpy().copy())
                r['ndown'].append(st['ndown'][i].cpu().numpy().copy()); r['corners'].append(st['corners'][i].cpu().numpy().copy())
                r['zmp'].append(st['zmp'][i].cpu().numpy().copy()); r['zmp_margin'].append(float(st['zmp_margin'][i])); r['sched_margin'].append(float(st['sched_margin'][i])); r['sole_gap'].append(float(st['sole_gap'][i]))
    names_j = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(1, m.njnt)]
    foot_geoms = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, 'foot.' + f) for f in env.foot_names]
    W = env.total_mass * env.gravity
    tau_lim = env.tau_lim.cpu().numpy(); w_lim = env.w_max.cpu().numpy() if env.w_max is not None else None
    jr = np.degrees(m.jnt_range[1:])
    sub = env.substeps * every                                        # physics steps per frame
    hz = 1.0 / float(m.opt.timestep)
    summary = {}
    for n in names:
        r = {k: np.array(v) for k, v in rec[n].items()}
        h = {k: np.array(v) for k, v in hf[n].items()}
        nf = len(r['qpos'])
        extra = {}
        d = dict(frames=int(nf), fell_at_s=fell[n], cmd=sc[n].get('cmd', sc[n].get('schedule')))
        if nf > 1:
            grf, other, cop = contact_forces(m, mu, h['q'], h['v'], h['c'], h['x'], foot_geoms)
            grf, other, hq, hv, htau = grf[:nf * sub], other[:nf * sub], h['q'][:nf * sub], h['v'][:nf * sub], h['tau'][:nf * sub]
            cop_f = cop[:nf * sub].reshape(nf, sub, 2)[:, -1]
            C_ = env.C
            cdn = r['corners'][:, :, :, 2] < (env.corner_z0.cpu().numpy()[None] + cfg['env']['contact_tol'])
            pts_ = r['corners'][:, :, :, :2].reshape(nf, -1, 2)
            com_m = poly_margin(r['com'][:, :2], pts_, cdn.reshape(nf, -1)) + env.pad          # exact polygon of the corners on the ground
            okc = ~np.isnan(cop_f).any(1)
            cop_m = np.where(okc, poly_margin(np.nan_to_num(cop_f), pts_, cdn.reshape(nf, -1)) + env.pad, np.nan)
            fz = grf[:, :, 2]
            on = fz > 0.02 * W                                        # a foot carrying more than 2 % of the weight
            g4 = fz.reshape(nf, sub, -1)
            extra = dict(cop=cop_f, com_margin_exact=com_m, cop_margin=cop_m, grf=grf.reshape(nf, sub, -1, 3)[:, -1], grf_peak=g4.max(1), contact_frac=on.reshape(nf, sub, -1).mean(1),
                         contact_sim=on.reshape(nf, sub, -1)[:, -1], hf_fz=fz.astype(np.float32), hf_other=other.astype(np.float32),
                         hf_jvel=hv[:, 6:].astype(np.float32), hf_tau=htau.astype(np.float32), hf_hull=np.concatenate([hq[:, :7], hv[:, :6]], 1).astype(np.float32),
                         hf_jpos=hq[:, 7:].astype(np.float32), hf_hz=hz)
            qp = r['qpos']
            T = (nf - 1) / fps
            yaw = np.unwrap(2 * np.arctan2(qp[:, 6], qp[:, 3]))
            sp = np.linalg.norm(hv[:, :2], axis=1)
            win = int(hz)                                              # 1 s
            sp1 = np.convolve(sp, np.ones(win) / win, mode='valid') if len(sp) >= win else np.array([sp.mean()])
            v_top = float(sp1.max())
            fast = sp > 0.6 * v_top
            L = env.hull_z0                                            # hip height standing = leg length for the Froude number
            flight = (~on).all(1)
            tds = [np.flatnonzero(on[1:, k] & ~on[:-1, k]) for k in range(on.shape[1])]
            per = np.concatenate([np.diff(t_[fast[t_]]) for t_ in tds if len(t_) > 1] or [np.array([])]) / hz
            per = per[per > 0.15]
            if fast.sum() > 2 * hz:                                    # stride period from the autocorrelation of the foot loads (touchdown bounces fool the interval count)
                fz_f = fz[fast] - fz[fast].mean(0); n_ = len(fz_f); lo_, hi_ = int(0.3 * hz), min(int(2.5 * hz), n_ // 2)
                ac = sum(np.correlate(fz_f[:, k], fz_f[:, k], 'full')[n_ - 1:] for k in range(fz_f.shape[1]))[:hi_]
                ac = ac / (np.arange(n_, n_ - hi_, -1) * max(ac[0] / n_, 1e-9))
                pk = [i for i in range(lo_, hi_ - 1) if ac[i] > ac[i - 1] and ac[i] >= ac[i + 1] and ac[i] > 0.3]
                if pk:
                    per = np.array([max((i for i in pk if i <= 1.2 * pk[0]), key=lambda i: ac[i]) / hz])
            quat = hq[:, 3:7]
            pitch = np.degrees(np.arcsin(np.clip(2 * (quat[:, 0] * quat[:, 2] - quat[:, 3] * quat[:, 1]), -1, 1)))
            roll = np.degrees(np.arctan2(2 * (quat[:, 0] * quat[:, 1] + quat[:, 2] * quat[:, 3]), 1 - 2 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)))
            jtype = [x.split('.')[0] for x in names_j]
            types = sorted(set(jtype), key=jtype.index)
            cols = {ty: [j for j, x in enumerate(jtype) if x == ty] for ty in types}
            hqj = np.degrees(hq[:, 7:])
            power = np.abs(htau * hv[:, 6:])
            c0 = np.array(sc[n]['cmd'], float) if 'cmd' in sc[n] else None
            yaw0 = yaw[0]; fwd = np.array([np.cos(yaw0), np.sin(yaw0)])
            # speed against command over the second half (steady), along the hull's own heading at each frame
            hh = nf // 2
            hd = np.stack([np.cos(yaw), np.sin(yaw)], 1)
            vfw = float(((qp[hh + 1:, :2] - qp[hh:-1, :2]) * hd[hh:-1]).sum(1).mean() * fps) if nf - hh > 2 else None
            wz_m = float((yaw[-1] - yaw[hh]) / ((nf - 1 - hh) / fps)) if nf - hh > 2 else None
            ndn = r['ndown']
            # slip of feet that carry load (more than 20 % of the weight in this frame and the one before), from the sole corners
            vcor = np.linalg.norm(np.diff(r['corners'][:, :, :, :2], axis=0), axis=3).mean(2) * fps
            gz = fz.reshape(nf, sub, -1)[:, -1]
            loaded = (gz[1:] > 0.2 * W) & (gz[:-1] > 0.2 * W)
            d.update(frames_soles_overlap=int((r['sole_gap'] < 0).sum()), min_sole_gap_m=round(float(r['sole_gap'].min()), 3))
            d.update(slip_loaded_mean_mm_s=(round(float(1000 * vcor[loaded].mean()), 2) if loaded.any() else None),
                     slip_loaded_peak_mm_s=(round(float(1000 * vcor[loaded].max()), 1) if loaded.any() else None),
                     slip_loaded_m_per_foot={f: round(float((vcor[:, k] * loaded[:, k]).sum() / fps), 4) for k, f in enumerate(env.foot_names)})
            single = (ndn > 0).sum(1) == 1
            d.update(cmd_speed=(None if c0 is None else [float(c0[0]), float(c0[2])]), speed_forward_steady=(None if vfw is None else round(vfw, 3)),
                     yaw_rate_steady=(None if wz_m is None else round(wz_m, 4)),
                     speed_ratio=(round(vfw / c0[0], 2) if (c0 is not None and vfw is not None and abs(c0[0]) > 1e-6) else None),
                     yaw_ratio=(round(wz_m / c0[2], 2) if (c0 is not None and wz_m is not None and abs(c0[2]) > 1e-6) else None),
                     frames_com_outside_exact=int((com_m < 0).sum()), min_com_margin_exact=round(float(com_m.min()), 3),
                     cop_min_margin=(round(float(np.nanmin(cop_m)), 3) if okc.any() else None), frames_cop_within_2cm_of_edge=int((cop_m < 0.02).sum()),
                     frames_single_support=int(single.sum()), frames_no_support=int(((ndn > 0).sum(1) == 0).sum()),
                     frames_edge_contact=int(((ndn > 0) & (ndn < C_)).any(1).sum()),
                     foot_lift_max_m={f: round(float(r['feet'][:, k, 2].max() - env.foot_z0), 3) for k, f in enumerate(env.foot_names)},
                     steps_taken={f: int(((ndn[1:, k] > 0) & (ndn[:-1, k] == 0)).sum()) for k, f in enumerate(env.foot_names)},
                     slip_m_per_foot={f: round(float(slip_d[n][k]), 4) for k, f in enumerate(env.foot_names)},
                     slip_mean_mm_s=round(float(1000 * slip_d[n].sum() / max(plant_t[n].sum(), 1e-9)), 2), slip_peak_m_s=round(slip_pk[n], 3),
                     travel_xy=[round(float(x), 3) for x in (qp[-1, :2] - qp[0, :2])], yaw_deg=round(float(np.degrees(yaw[-1] - yaw[0])), 1),
                     mean_speed=round(float(np.linalg.norm(qp[-1, :2] - qp[0, :2]) / T), 3),
                     frames_com_outside=int((r['margin'] < 0).sum()), min_margin=round(float(r['margin'].min()), 3),
                     frames_foot_up=int((r['contact'].sum(1) < r['contact'].shape[1]).sum()),
                     peak_torque_ratio=round(float(np.abs(htau / tau_lim)[:, tau_lim > 10.0].max()), 2),
                     torque_share_p99={ty: round(float(np.percentile(np.abs(htau[:, c] / tau_lim[c]), 99)), 2) for ty, c in cols.items() if tau_lim[c[0]] > 10.0},
                     hull_z_range=[round(float(hq[:, 2].min()), 3), round(float(hq[:, 2].max()), 3)],
                     top_speed_1s_m_s=round(v_top, 3), peak_speed_m_s=round(float(sp.max()), 3), froude=round(v_top ** 2 / (env.gravity * L), 3), leg_length_m=round(L, 3),
                     grf_peak_total_x_weight=round(float(fz.sum(1).max() / W), 2), grf_peak_foot_x_weight=round(float(fz.max() / W), 2),
                     grf_peak_horizontal_x_weight=round(float(np.linalg.norm(grf[:, :, :2].sum(1), axis=1).max() / W), 2),
                     other_contact_peak_x_weight=round(float(other.max() / W), 3),
                     flight_fraction_when_fast=round(float(flight[fast].mean()), 3) if fast.any() else None,
                     duty_factor_when_fast=round(float(on[fast].mean()), 3) if fast.any() else None,
                     stride_period_s=round(float(np.median(per)), 3) if len(per) else None,
                     stride_length_m=round(float(np.median(per)) * v_top, 2) if len(per) else None,
                     pitch_deg=[round(float(pitch.min()), 1), round(float(pitch.max()), 1)], roll_deg=[round(float(roll.min()), 1), round(float(roll.max()), 1)],
                     hull_vz_m_s=[round(float(hv[:, 2].min()), 2), round(float(hv[:, 2].max()), 2)],
                     torque_peak_kNm={ty: round(float(np.abs(htau[:, c]).max() / 1000), 1) for ty, c in cols.items()},
                     torque_limit_kNm={ty: round(float(tau_lim[c].max() / 1000), 1) for ty, c in cols.items()},
                     torque_at_limit_share={ty: round(float((np.abs(htau[:, c]) > 0.98 * tau_lim[c]).mean()), 3) for ty, c in cols.items()},
                     joint_speed_peak_rad_s={ty: round(float(np.abs(hv[:, 6:][:, c]).max()), 2) for ty, c in cols.items()},
                     joint_speed_limit_rad_s=({ty: round(float(w_lim[c].max()), 2) for ty, c in cols.items()} if w_lim is not None else None),
                     joint_speed_over_limit_share=({ty: round(float((np.abs(hv[:, 6:][:, c]) > w_lim[c]).mean()), 4) for ty, c in cols.items()} if w_lim is not None else None),
                     joint_power_peak_kW={ty: round(float(power[:, c].max() / 1000), 1) for ty, c in cols.items()},
                     power_total_peak_kW=round(float(power.sum(1).max() / 1000), 1), power_total_mean_when_fast_kW=round(float(power.sum(1)[fast].mean() / 1000), 1) if fast.any() else None,
                     joint_range_deg={ty: [round(float(hqj[:, c].min()), 1), round(float(hqj[:, c].max()), 1), float(jr[c[0], 0]), float(jr[c[0], 1])] for ty, c in cols.items()},
                     joint_at_limit_share={ty: round(float(((hqj[:, c] < jr[c[0], 0] + 0.5) | (hqj[:, c] > jr[c[0], 1] - 0.5)).mean()), 4) for ty, c in cols.items()})
        np.savez(os.path.join(out_dir, n + '.npz'), fps=fps, joint_names=np.array(names_j), foot_names=np.array(env.foot_names),
                 cmd=np.array(_cmd_at(sc[n], 0.0)), q0=env.q0.cpu().numpy(), weight_n=W, **r, **extra)
        summary[n] = d
    json.dump(summary, open(os.path.join(out_dir, 'summary.json'), 'w'), indent=1)
    if video:
        try:
            render(env.mjm, {n: np.array(rec[n]['qpos']) for n in names}, out_dir, fps)
        except Exception as ex_:                                   # no GL on a headless box: set MUJOCO_GL=egl
            print('sim preview not rendered:', repr(ex_))
    return summary


def render(mjm, clips, out_dir, fps):
    import mujoco, imageio
    d = mujoco.MjData(mjm)
    r = mujoco.Renderer(mjm, 360, 640)
    kid = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_KEY, 'stand')
    hz0 = float(mjm.key_qpos[kid][2]) if kid >= 0 else 1.5
    ext = float(mjm.stat.extent); czc = float(mjm.stat.center[2])
    cam = mujoco.MjvCamera(); cam.distance = 0.6 + 1.15 * ext; cam.elevation = -8; cam.azimuth = 115
    for n, qp in clips.items():
        if len(qp) == 0:
            continue
        w = imageio.get_writer(os.path.join(out_dir, 'sim_' + n + '.mp4'), fps=fps, macro_block_size=None)
        for q in qp:
            d.qpos[:] = q; mujoco.mj_forward(mjm, d)
            cam.lookat[:] = (q[0], q[1], 0.8 * czc)
            r.update_scene(d, cam); w.append_data(r.render())
        w.close()
    r.close()
