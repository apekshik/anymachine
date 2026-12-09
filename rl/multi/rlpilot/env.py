"""Batched legged-walker environment on MuJoCo Warp (GPU stepping), flat ground.

Robot conventions read from the MJCF (nothing robot-specific is typed here):
  body 1 = hull with a free joint; every other joint is an actuated hinge with a position actuator, in joint order;
  one site per foot whose name starts with "foot" (contact = site lower than its rest height + tolerance);
  keyframe "stand": the rest pose and the PD targets that hold it under the model's own gravity.
Everything else (gravity, gait, rewards, commands, randomisation) comes from the config dict.
"""
import math
import numpy as np
import torch
import mujoco
import warp as wp
import mujoco_warp as mjw

wp.config.quiet = True


def quat_rotate_inv(q, v):
    """Rotate world vector v into the frame of quaternion q (w, x, y, z)."""
    w, u = q[:, :1], q[:, 1:]
    t = 2.0 * torch.cross(u, v, dim=-1)
    return v - w * t + torch.cross(u, t, dim=-1)


def support_margin(com, feet, down, pad):
    """Signed distance (m) from com (N,2) to the edge of the convex hull of the feet (N,F,2) that are down (N,F) bool:
    positive inside. Fewer than three feet down: minus the distance to the line / point; none: -1."""
    N, F, _ = feet.shape
    best = torch.full((N,), 1e3, device=com.device)
    any_edge = torch.zeros(N, dtype=torch.bool, device=com.device)
    nd = down.sum(1)
    for i in range(F):
        for j in range(i + 1, F):
            e = feet[:, j] - feet[:, i]
            L = e.norm(dim=1).clamp_min(1e-6)
            nrm = torch.stack([-e[:, 1], e[:, 0]], 1) / L[:, None]
            dc = ((com - feet[:, i]) * nrm).sum(1)
            pos = torch.zeros(N, dtype=torch.bool, device=com.device)
            neg = torch.zeros(N, dtype=torch.bool, device=com.device)
            for k in range(F):
                if k in (i, j):
                    continue
                dk = ((feet[:, k] - feet[:, i]) * nrm).sum(1)
                pos |= down[:, k] & (dk > 1e-6)
                neg |= down[:, k] & (dk < -1e-6)
            both = down[:, i] & down[:, j]
            edge = both & ~(pos & neg)
            sgn = torch.where(neg & ~pos, -dc, dc)
            sgn = torch.where(~pos & ~neg, -dc.abs(), sgn)            # only two feet down: a line, never inside
            best = torch.where(edge & (sgn < best), sgn, best)
            any_edge |= edge
    one = feet[torch.arange(N, device=com.device), down.float().argmax(1)]
    d1 = -(com - one).norm(dim=1)
    out = torch.where(any_edge, best, torch.where(nd == 1, d1, torch.full_like(best, -1.0)))
    return out + pad


def hull_margin(p, pts, mask, dirs):
    """Signed distance (m) from p (N,2) to the edge of the convex hull of the points pts (N,P,2) whose mask (N,P) is
    set: positive inside. The hull is taken as the intersection of the half planes with the K outward normals `dirs`
    (K,2), which is the hull itself for a line or a point and slightly generous at the corners of a polygon (K = 32:
    at most 0.5 % of the distance to the corner). No point set: -1."""
    proj = pts @ dirs.T                                               # (N,P,K)
    proj = torch.where(mask[:, :, None], proj, torch.full_like(proj, -1e6))
    h = proj.max(1).values                                            # support function (N,K)
    m = (h - p @ dirs.T).min(1).values
    return torch.where(mask.any(1), m, torch.full_like(m, -1.0))


class WalkerEnv:
    def __init__(self, model_path, cfg, num_envs, device='cuda:0', seed=0):
        self.cfg = cfg
        self.N = N = num_envs
        self.device = torch.device(device)
        self.gen = torch.Generator(device=self.device); self.gen.manual_seed(seed)
        e = cfg['env']
        m = mujoco.MjModel.from_xml_path(model_path)
        g_model = -float(m.opt.gravity[2])
        self.gravity = float(e.get('gravity', g_model))
        m.opt.gravity[2] = -self.gravity
        sc = e.get('actuator_scale', 1.0)                           # one number, or {joint type: number} (name before the dot)
        an = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(m.nu)]
        sc = np.array([float(sc[a.split('.')[0]]) if isinstance(sc, dict) else float(sc) for a in an])
        m.actuator_gainprm[:, 0] *= sc; m.actuator_biasprm[:, 1:3] *= sc[:, None]; m.actuator_forcerange[:] *= sc[:, None]
        self.act_names = an
        asc = e['action_scale']                                      # rad per unit action: one number, or {joint type: number, default: number}
        self._act_scale_np = np.array([float(asc.get(a.split('.')[0], asc.get('default', 0.4))) if isinstance(asc, dict) else float(asc) for a in an])
        m.opt.ls_iterations = max(int(m.opt.ls_iterations), 16)
        self.mjm = m
        self.nu = m.nu
        self.substeps = int(e['substeps'])
        self.dt = float(m.opt.timestep) * self.substeps
        kid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, 'stand')
        d = mujoco.MjData(m)
        mujoco.mj_resetDataKeyframe(m, d, kid)
        d.ctrl[:] = m.key_ctrl[kid] * (self.gravity / g_model) / sc
        mujoco.mj_forward(m, d)
        shift = e.get('stance_shift')
        if shift and any(abs(v) > 1e-9 for v in shift):
            self._shift_stance(m, d, np.array(shift, dtype=float))
        T = lambda a: torch.tensor(np.array(a), dtype=torch.float32, device=self.device)
        self.q0 = T(d.qpos); self.stand_ctrl = T(d.ctrl); self.act_scale = T(self._act_scale_np)
        self.ctrl_lo, self.ctrl_hi = T(m.actuator_ctrlrange[:, 0]), T(m.actuator_ctrlrange[:, 1])
        self.tau_lim = T(m.actuator_forcerange[:, 1])
        self.foot_sites = [i for i in range(m.nsite) if mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_SITE, i).startswith('foot')]
        self.foot_names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_SITE, i).split('.')[-1] for i in self.foot_sites]
        self.F = len(self.foot_sites)
        self.foot_bodies = [int(m.site_bodyid[i]) for i in self.foot_sites]
        self.foot_z0 = float(np.mean([d.site_xpos[i][2] for i in self.foot_sites]))
        # flat feet: the sole's corner sites "sole.<leg>.<k>" (k = 0, 3 at the heel end, 1, 2 at the toe end). A model
        # without them has point feet: one "corner" per foot, the foot site itself, widened by env.pad_radius.
        sid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, n)
        self.flat_feet = all(sid('sole.%s.%d' % (f, k)) >= 0 for f in self.foot_names for k in range(4))
        self.C = 4 if self.flat_feet else 1
        self.corner_sites = [sid('sole.%s.%d' % (f, k)) for f in self.foot_names for k in range(4)] if self.flat_feet else list(self.foot_sites)
        cz = np.array([d.site_xpos[i] for i in self.corner_sites]).reshape(self.F, self.C, 3)
        self.corner_z0 = torch.tensor(cz[:, :, 2], dtype=torch.float32, device=self.device)
        self.sole_len = torch.tensor(np.maximum(np.linalg.norm(cz[:, 1] - cz[:, 0], axis=1), 1e-3) if self.flat_feet else np.ones(self.F), dtype=torch.float32, device=self.device)
        self.sole_size = [[float(np.linalg.norm(cz[f, 1] - cz[f, 0])), float(np.linalg.norm(cz[f, 3] - cz[f, 0]))] for f in range(self.F)] if self.flat_feet else None
        ang = torch.arange(32, device=self.device) * (2 * math.pi / 32)
        self.dirs = torch.stack([torch.cos(ang), torch.sin(ang)], 1)
        self.pad = 0.0 if self.flat_feet else float(e['pad_radius'])
        self.hull_z0 = float(d.qpos[2])
        self.total_mass = float(m.body_mass.sum())
        # knees etc.: bodies that must stay off the ground (every body's frame origin except the last link of each leg)
        self.wm = mjw.put_model(m, batch_sizes={'geom_friction': N})
        try:
            self.wm.opt.warn_overflow = 0
        except Exception:
            pass
        self.wd = mjw.put_data(m, d, nworld=N, nconmax=int(e.get('nconmax', 16)), njmax=int(e.get('njmax', 64)))
        v = lambda a: wp.to_torch(a)
        self.qpos, self.qvel, self.ctrl = v(self.wd.qpos), v(self.wd.qvel), v(self.wd.ctrl)
        self.site_xpos, self.subtree_com, self.xpos = v(self.wd.site_xpos), v(self.wd.subtree_com), v(self.wd.xpos)
        self.act_force, self.xfrc = v(self.wd.actuator_force), v(self.wd.xfrc_applied)
        self.friction = v(self.wm.geom_friction)
        mjw.step(self.wm, self.wd)                                   # compiles the kernels
        with wp.ScopedCapture() as cap:
            for _ in range(self.substeps):
                mjw.step(self.wm, self.wd)
        self.graph = cap.graph
        with wp.ScopedCapture() as cap1:                             # one physics step, for recording every step
            mjw.step(self.wm, self.wd)
        self.graph1 = cap1.graph
        g = cfg['gait']
        self.period = float(g['period']); self.swing = float(g['swing_fraction']); self.clear = float(g['clearance'])
        self.offsets = T([g['phase_offsets'][n] for n in self.foot_names])
        # learned clock rate: one extra action sets how fast the gait clock runs, between lo and hi times 1/period
        self.rate_rng = g.get('learned_rate')
        self.active_speed = float(g.get('active_speed', 0.0))       # the clock keeps running while the hull is faster than this
        self.num_act = self.nu + (1 if self.rate_rng else 0)
        self.num_obs = 3 + 3 + 3 + 3 + 3 + 1 + 2 * self.nu + self.num_act + 3 + (1 if self.rate_rng else 0) + self.F
        self.heel_win = float(g.get('heel_fraction', 0.0)); self.toe_win = float(g.get('toe_fraction', 0.0))   # of the cycle: sole may roll on at touchdown / off before lift
        self.shift_lead = float(g.get('shift_lead', 0.0))            # of the cycle before lift-off in which the weight must already be off the foot
        rz_ = cfg['randomise']                                        # pushes scale with mass: push_dv (m/s of hull speed change) wins over push_impulse
        self.push_imp = float(rz_['push_dv']) * self.total_mass if 'push_dv' in rz_ else float(rz_['push_impulse'])
        c_ = cfg['commands']
        rx_, ry_ = c_.get('vx_range', [-c_['vx'], c_['vx']]), c_.get('vy_range', [-c_['vy'], c_['vy']])
        self.axis_w = T([float(max(abs(rx_[0]), abs(rx_[1])) > 0), float(max(abs(ry_[0]), abs(ry_[1])) > 0), float(c_['wz'] > 0)])   # axes that are commanded at all
        ws = e.get('max_joint_speed')                               # rad/s: the joint targets never move faster than this
        self.max_dq = None if not ws else T([float(ws[a.split('.')[0]]) if isinstance(ws, dict) else float(ws) for a in an]) * self.dt
        self.w_max = None if not ws else self.max_dq / self.dt
        cur = cfg['commands'].get('curriculum')
        self.cmd_scale = float(cur['start']) if cur else 1.0
        self._cur_n = 0; self._cur_sum = 0.0; self._cur_cnt = 0.0; self._cur_fall = 0.0
        self._bad = torch.zeros(N, dtype=torch.bool, device=self.device); self._bad_n = 0
        z = lambda *s: torch.zeros(*s, device=self.device)
        self.cmd = z(N, 3); self.phase = z(N); self.act = z(N, self.num_act); self.act_prev = z(N, self.num_act); self.act_prev2 = z(N, self.num_act)
        self.rate = torch.ones(N, device=self.device)
        self.target = self.stand_ctrl.repeat(N, 1).clone()
        self.vel_ema = z(N, 3); self.t = torch.zeros(N, dtype=torch.long, device=self.device)
        self.cmd_t = z(N); self.push_t = z(N); self.push_left = z(N); self.push_f = z(N, 3)
        self.foot_prev = z(N, self.F, 3); self.qvel_prev = z(N, self.nu); self.hullv_prev = z(N, 3)
        self.air_time = z(N, self.F)
        self.cor_prev = z(N, self.F, self.C, 3); self.com_prev = z(N, 3); self.com_vel = z(N, 3); self.com_acc = z(N, 3); self.cfrac = torch.ones(N, self.F, device=self.device)
        self.max_len = int(e['episode_seconds'] / self.dt)
        self.eval_mode = False
        self.extras = {}
        self.reset(torch.arange(N, device=self.device))
        self._refresh()

    @staticmethod
    def _shift_stance(m, d, shift):
        """Standing pose with the hull moved by `shift` (m, hull frame) over the feet: leg angles by damped least
        squares on each foot site, then the PD targets that hold that pose (static torques from a stiff settle).
        Leaves the result in d.qpos and d.ctrl."""
        sites = [i for i in range(m.nsite) if mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_SITE, i).startswith('foot')]
        target = {i: d.site_xpos[i].copy() - shift for i in sites}
        q_rest = d.qpos.copy()
        jac = np.zeros((3, m.nv))
        for _ in range(200):
            mujoco.mj_forward(m, d)
            for i in sites:
                err = target[i] - d.site_xpos[i]
                mujoco.mj_jacSite(m, d, jac, None, i)
                J = jac[:, 6:]
                dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(3), err)
                d.qpos[7:] += 0.5 * dq
            d.qpos[7:] = np.clip(d.qpos[7:], m.jnt_range[1:, 0] + 0.02, m.jnt_range[1:, 1] - 0.02)
        q_des = d.qpos[7:].copy()
        import copy
        m2 = copy.copy(m)
        m2.actuator_gainprm[:, 0] = 2e7; m2.actuator_biasprm[:, 1] = -2e7; m2.actuator_biasprm[:, 2] = -2e6
        m2.actuator_forcerange[:] = np.array([-1e9, 1e9])
        d2 = mujoco.MjData(m2)
        d2.qpos[:] = d.qpos; d2.ctrl[:] = q_des
        for _ in range(int(3.0 / m2.opt.timestep)):
            mujoco.mj_step(m2, d2)
        tau = d2.actuator_force.copy()
        d.qpos[:] = d2.qpos; d.qpos[0:2] = q_rest[0:2]; d.qvel[:] = 0
        d.ctrl[:] = q_des + tau / m.actuator_gainprm[:, 0]
        mujoco.mj_forward(m, d)

    # ------------------------------------------------------------------------------------------ helpers
    def rand(self, *shape, lo=0.0, hi=1.0):
        return lo + (hi - lo) * torch.rand(*shape, device=self.device, generator=self.gen)

    def _sample_cmd(self, mask):
        """New commands for the worlds in mask (bool, N). Everything is computed for all worlds and selected: no
        variable-size indexing, so no GPU->CPU round trip."""
        c = self.cfg['commands']
        n = self.N
        rx, ry = c.get('vx_range', [-c['vx'], c['vx']]), c.get('vy_range', [-c['vy'], c['vy']])
        cmd = torch.stack([self.rand(n, lo=rx[0], hi=rx[1]), self.rand(n, lo=ry[0], hi=ry[1]), self.rand(n, lo=-c['wz'], hi=c['wz'])], 1)
        cmd[:, :2] *= self.cmd_scale                                 # curriculum on speed (1 without one)
        if c.get('top_share'):                                       # a share of commands at the top of the current range, straight
            top = self.rand(n) < c['top_share']
            hi = torch.tensor(c['top_cmd'], dtype=torch.float32, device=self.device) * self.cmd_scale
            cmd = torch.where(top[:, None], torch.cat([hi, hi.new_zeros(1)])[None].expand(n, 3), cmd)
        mode = self.rand(n)
        # a share of single-axis commands (pure sideways, pure forward, pure turn) and a share of standing
        k = c.get('single_axis', 0.45)
        axis = torch.multinomial(self.axis_w.expand(n, -1), 1, generator=self.gen)[:, 0]
        onehot = torch.nn.functional.one_hot(axis, 3).float()
        cmd = torch.where((mode < k)[:, None], cmd * onehot, cmd)
        cmd = torch.where((mode > 1 - c['stand'])[:, None], torch.zeros_like(cmd), cmd)
        small = (cmd[:, :2].norm(dim=1) < c['deadband']) & (cmd[:, 2].abs() < c['deadband'])
        cmd = torch.where(small[:, None], torch.zeros_like(cmd), cmd)
        self.cmd = torch.where(mask[:, None], cmd, self.cmd)
        self.cmd_t = torch.where(mask, self.rand(n, lo=c['resample'][0], hi=c['resample'][1]), self.cmd_t)

    def reset(self, ids):
        """Reset the worlds listed in ids (kept for callers that have a list)."""
        mask = torch.zeros(self.N, dtype=torch.bool, device=self.device); mask[ids] = True
        self.reset_mask(mask)

    def reset_mask(self, mask):
        n = self.N; r = self.cfg['randomise']
        m1 = mask[:, None]
        q = self.q0.repeat(n, 1).clone()
        yaw = self.rand(n, lo=-math.pi, hi=math.pi)
        q[:, 3] = torch.cos(yaw / 2); q[:, 6] = torch.sin(yaw / 2)
        q[:, 7:] += self.rand(n, self.nu, lo=-r['joint_noise'], hi=r['joint_noise'])
        q[:, 2] += 0.01
        self.qpos[:] = torch.where(m1, q, self.qpos)
        self.qvel[:] = torch.where(m1, torch.zeros_like(self.qvel), self.qvel)
        self.ctrl[:] = torch.where(m1, self.stand_ctrl[None].expand(n, -1), self.ctrl)
        self.target = torch.where(m1, self.stand_ctrl[None].expand(n, -1), self.target)
        self.xfrc[:] = torch.where(mask[:, None, None], torch.zeros_like(self.xfrc), self.xfrc)
        mu = self.rand(n, lo=r['friction'][0], hi=r['friction'][1])
        self.friction[:, :, 0] = torch.where(m1, mu[:, None].expand(-1, self.friction.shape[1]), self.friction[:, :, 0])
        for name in ('act', 'act_prev', 'act_prev2', 'vel_ema', 'qvel_prev', 'hullv_prev', 'push_f', 'air_time'):
            b = getattr(self, name)
            setattr(self, name, torch.where(m1, torch.zeros_like(b), b))
        self.rate = torch.where(mask, torch.ones_like(self.rate), self.rate)
        self.phase = torch.where(mask, self.rand(n), self.phase)
        self.t = torch.where(mask, torch.zeros_like(self.t), self.t)
        self.push_left = torch.where(mask, torch.zeros_like(self.push_left), self.push_left)
        self.push_t = torch.where(mask, self.rand(n, lo=r['push_interval'][0], hi=r['push_interval'][1]), self.push_t)
        if not self.eval_mode:
            self._sample_cmd(mask)
        self.foot_prev = torch.where(mask[:, None, None], torch.full_like(self.foot_prev, float('nan')), self.foot_prev)
        self.com_vel = torch.where(m1, torch.zeros_like(self.com_vel), self.com_vel)
        self.com_acc = torch.where(m1, torch.zeros_like(self.com_acc), self.com_acc)
        self.cfrac = torch.where(m1, torch.ones_like(self.cfrac), self.cfrac)

    def _refresh(self):
        q, v = self.qpos, self.qvel
        self.quat = q[:, 3:7]
        self.lin_b = quat_rotate_inv(self.quat, v[:, 0:3])
        self.ang_b = v[:, 3:6]
        gz = torch.zeros(self.N, 3, device=self.device); gz[:, 2] = -1
        self.grav_b = quat_rotate_inv(self.quat, gz)
        self.jpos = q[:, 7:] - self.q0[7:]
        self.jvel = v[:, 6:]

    def gait(self):
        active = (self.cmd.abs().sum(1) > 0)
        if self.active_speed > 0:
            active = active | (self.vel_ema[:, :2].norm(dim=1) > self.active_speed)
        ph = (self.phase[:, None] + self.offsets[None]) % 1.0
        swing = (ph < self.swing) & active[:, None]
        u = (ph / self.swing).clamp(0, 1)
        zdes = self.foot_z0 + self.clear * torch.sin(math.pi * u) * swing
        return active, swing, zdes

    def obs(self):
        active, _, _ = self.gait()
        a = active.float()[:, None]
        ph = 2 * math.pi * self.phase[:, None]
        o = torch.cat([self.lin_b, self.ang_b, self.grav_b, self.cmd, self.vel_ema, (self.qpos[:, 2:3] - self.hull_z0),
                       self.jpos, self.jvel * 0.2, self.act, torch.sin(ph) * a, torch.cos(ph) * a, a, self.cfrac] + ([self.rate[:, None] - 1.0] if self.rate_rng else []), 1)
        return torch.nan_to_num(o, nan=0.0, posinf=10.0, neginf=-10.0).clamp(-20, 20)

    # ------------------------------------------------------------------------------------------ step
    def step(self, action, substep_cb=None):
        """substep_cb(k): called after each physics step (recording); the steps are then launched one by one."""
        e, R = self.cfg['env'], self.cfg['rewards']
        dt = self.dt
        action = action.clamp(-1.0, 1.0)
        self.act_prev2 = self.act_prev; self.act_prev = self.act; self.act = action
        if self.rate_rng:
            lo, hi = self.rate_rng
            self.rate = self.rate + 0.25 * ((lo + (hi - lo) * 0.5 * (action[:, self.nu] + 1.0)) - self.rate)
        want = self.stand_ctrl + self.act_scale * action[:, :self.nu]
        al = e['target_filter']
        new = (al * self.target + (1 - al) * want)
        if self.max_dq is not None:                                  # joint-speed limit on the targets, inside the joint range
            new = torch.minimum(torch.maximum(new, self.target - self.max_dq), self.target + self.max_dq)
            new = torch.minimum(torch.maximum(new, self.ctrl_lo), self.ctrl_hi)
        self.target = new
        self.ctrl[:] = torch.minimum(torch.maximum(self.target, self.ctrl_lo), self.ctrl_hi)
        # pushes: a force on the hull for a short time
        self.xfrc[:, 1, 0:3] = self.push_f * (self.push_left > 0).float()[:, None]
        if substep_cb is None:
            wp.capture_launch(self.graph)
        else:
            for k in range(self.substeps):
                wp.capture_launch(self.graph1); substep_cb(k)
        self.t += 1
        self.push_left -= dt
        self._refresh()
        N = self.N
        bad = torch.isnan(self.qpos).any(1) | torch.isnan(self.qvel).any(1) | (self.qvel.abs().max(1).values > 1e3)
        active, swing, zdes = self.gait()
        feet = self.site_xpos[:, self.foot_sites]                                   # (N, F, 3)
        fresh = torch.isnan(self.foot_prev).any(2).any(1)
        self.foot_prev = torch.where(fresh[:, None, None], feet, self.foot_prev)
        fvel = (feet - self.foot_prev) / dt
        self.foot_prev = feet.clone()
        F, C = self.F, self.C
        cor = self.site_xpos[:, self.corner_sites].reshape(N, F, C, 3)              # sole corners (or the foot point)
        self.cor_prev = torch.where(fresh[:, None, None, None], cor, self.cor_prev)
        cvel = (cor - self.cor_prev) / dt
        self.cor_prev = cor.clone()
        cdown = cor[:, :, :, 2] < self.corner_z0 + e['contact_tol']                 # (N, F, C) corners on the ground
        ndown = cdown.sum(2)
        contact = ndown > 0                                                         # the foot touches
        flat = ndown == C                                                           # the whole sole is down
        self.cfrac = ndown.float() / C
        com = self.subtree_com[:, 1]
        com = torch.where(torch.isnan(com), torch.zeros_like(com), com)
        self.com_prev = torch.where(fresh[:, None], com, self.com_prev)
        cv = (com - self.com_prev) / dt
        self.com_prev = com.clone()
        ca = torch.where(fresh[:, None], torch.zeros_like(cv), (cv - self.com_vel) / dt)
        self.com_vel = cv
        self.com_acc = self.com_acc + (dt / 0.15) * (ca - self.com_acc)             # 0.15 s low-pass
        pts = cor[:, :, :, :2].reshape(N, F * C, 2)
        # support polygon: convex hull of the sole corners that are on the ground
        margin = hull_margin(com[:, :2], pts, cdown.reshape(N, F * C), self.dirs) + self.pad
        # where the ground force has to act for this motion (zero-moment point from the centre of mass's acceleration)
        zmp = com[:, :2] - (com[:, 2:3] - self.foot_z0) / self.gravity * self.com_acc[:, :2]
        zmp_margin = hull_margin(zmp, pts, cdown.reshape(N, F * C), self.dirs) + self.pad
        # the support the clock promises: feet that are down and neither swinging nor about to lift
        ph_f = (self.phase[:, None] + self.offsets[None]) % 1.0
        leaving = (swing | ((ph_f > 1.0 - self.shift_lead) & active[:, None]))
        xg = R.get('xcom_gain', 0.0)                                                # 0: centre of mass; 1: capture point
        xcom = com[:, :2] + xg * self.com_vel[:, :2] * math.sqrt(max(self.hull_z0, 0.1) / self.gravity)
        # the point that has to be inside it: 'zmp' (the weight is on the feet that stay: a dynamic walk), or 'com'
        # (with xcom_gain: the capture point), which asks for a statically balanced walk
        sp = zmp if R.get('shift_point', 'com') == 'zmp' else xcom
        sched_margin = hull_margin(sp, pts, (cdown & ~leaving[:, :, None]).reshape(N, F * C), self.dirs) + self.pad
        # velocity tracking on a running mean (the hull has to sway to shift weight)
        tau = self.cfg['commands']['track_tau']
        k = dt / tau
        self.vel_ema = self.vel_ema + k * (torch.cat([self.lin_b[:, :2], self.ang_b[:, 2:3]], 1) - self.vel_ema)
        r = {}
        s = R['track_sigma']
        cn = self.cmd[:, :2].norm(dim=1)
        s0 = s[0] + R.get('track_sigma_rel', 0.0) * cn               # wider tolerance at higher commanded speed
        r['track_lin'] = torch.exp(-((self.cmd[:, :2] - self.vel_ema[:, :2]) ** 2).sum(1) / s0 ** 2)
        r['track_yaw'] = torch.exp(-((self.cmd[:, 2] - self.vel_ema[:, 2]) ** 2) / s[1] ** 2)
        r['track_now'] = torch.exp(-((self.cmd[:, :2] - self.lin_b[:, :2]) ** 2).sum(1) / (3 * s0) ** 2)
        along = (self.vel_ema[:, :2] * self.cmd[:, :2]).sum(1) / cn.clamp(min=1e-6)
        r['track_prog'] = (along.clamp(min=-1.0) / cn.clamp(min=0.3)).clamp(max=1.0) * (cn > 0).float()   # share of the commanded speed reached
        r['joint_speed'] = ((self.jvel.abs() - self.w_max).clamp(min=0) ** 2).sum(1) if self.w_max is not None else torch.zeros(N, device=self.device)
        r['pose_all'] = (self.jpos ** 2).sum(1)
        lf = R.get('lean_free_deg', [0.0, 0.0])                       # [roll, pitch] the hull may lean without penalty
        roll_a = torch.asin(self.grav_b[:, 1].clamp(-1, 1)).abs(); pitch_a = torch.asin(self.grav_b[:, 0].clamp(-1, 1)).abs()
        r['upright'] = (roll_a - math.radians(lf[0])).clamp(min=0) ** 2 + (pitch_a - math.radians(lf[1])).clamp(min=0) ** 2
        r['height'] = (self.qpos[:, 2] - self.hull_z0 - R.get('height_offset', 0.0)) ** 2
        r['hull_vz'] = self.lin_b[:, 2] ** 2
        r['hull_wxy'] = (self.ang_b[:, :2] ** 2).sum(1)
        hv = self.qvel[:, 0:3]
        acc = (hv - self.hullv_prev) / dt
        r['hull_acc'] = (acc ** 2).sum(1); self.hullv_prev = hv.clone()
        # ground force proxy: the hull's acceleration plus gravity, in units of g, is about total ground force / weight.
        # Penalised only above rewards.grf_free (heavy footfalls are fine, hammer blows are not).
        gf = torch.stack([acc[:, 0], acc[:, 1], acc[:, 2] + self.gravity], 1).norm(dim=1) / self.gravity
        r['grf_over'] = (gf - R.get('grf_free', 2.5)).clamp(min=0) ** 2
        r['action_rate'] = ((self.act - self.act_prev) ** 2).sum(1)
        r['action_acc'] = ((self.act - 2 * self.act_prev + self.act_prev2) ** 2).sum(1)
        r['joint_vel'] = (self.jvel ** 2).sum(1)
        r['joint_acc'] = (((self.jvel - self.qvel_prev) / dt) ** 2).sum(1); self.qvel_prev = self.jvel.clone()
        r['torque'] = ((self.act_force / self.tau_lim) ** 2).sum(1)
        powered = (self.tau_lim > 10.0).float()                      # not the do-nothing actuators of linkage-driven joints
        r['torque_high'] = (((self.act_force / self.tau_lim).abs() - R.get('torque_free', 0.8)).clamp(min=0) ** 2 * powered).sum(1)   # motors near their limit
        lim = ((self.qpos[:, 7:] - (self.ctrl_lo + 0.05)).clamp(max=0) ** 2 + (self.qpos[:, 7:] - (self.ctrl_hi - 0.05)).clamp(min=0) ** 2).sum(1)
        r['joint_limit'] = lim
        cd = cdown.float()
        r['slip'] = (cd * (cvel[..., :2] ** 2).sum(3).clamp(max=R.get('slip_clip', 0.1))).sum((1, 2)) / C   # (m/s)^2 of the corners on the ground, clipped (a planted sole that turns counts too)
        r['slip_lin'] = (cd * cvel[..., :2].norm(dim=3).clamp(max=0.5)).sum((1, 2)) / C                    # m/s
        ph = ((self.phase[:, None] + self.offsets[None]) % 1.0) / self.swing
        r['swing_contact'] = (swing & contact & (ph > 0.25) & (ph < 0.75)).float().sum(1)       # a foot dragged through its swing
        # gait: planted in stance, on the arc in swing
        zerr = feet[:, :, 2] - zdes
        act_f = active[:, None]
        heelw = (~swing) & act_f & (ph_f < self.swing + self.heel_win)              # just after touchdown: the sole may still be rolling on
        toew = (~swing) & act_f & (ph_f > 1.0 - self.toe_win)                       # just before lift-off: it may roll off over the toe
        roll_ok = heelw | toew
        r['stance'] = ((~swing) & (flat | (roll_ok & contact))).float().mean(1)
        r['edge_contact'] = (contact & ~flat & ~roll_ok & ~swing).float().sum(1)    # standing on an edge or a corner of the sole
        spread = cor[:, :, :, 2].max(2).values - cor[:, :, :, 2].min(2).values
        near = cor[:, :, :, 2].min(2).values < self.corner_z0.min(1).values + 3 * e['contact_tol']
        r['feet_flat'] = ((spread / self.sole_len) * torch.where(near, 1.0, R.get('swing_flat_share', 0.3))).sum(1)   # rad of sole tilt, full weight near the ground
        if C == 4:
            front = cdown[:, :, 1] | cdown[:, :, 2]; rear = cdown[:, :, 0] | cdown[:, :, 3]
            r['toe_stub'] = ((swing & (ph_f / self.swing > 0.15) & front) | (heelw & front & ~rear)).float().sum(1)   # toe on the ground in swing, or landing toe first
        else:
            r['toe_stub'] = torch.zeros(N, device=self.device)
        r['shift_margin'] = (R.get('shift_target', 0.05) - sched_margin).clamp(0, R.get('shift_cap', 0.5))
        # soles must not pass through each other (the model has no self-collision): plan-view gap between every two sole
        # rectangles by the separating-axis test, whatever their heights (there is machinery above a sole)
        sole_gap = torch.full((N,), 10.0, device=self.device)
        if C == 4:
            cxy = cor[..., :2]
            ax = torch.stack([cxy[:, :, 1] - cxy[:, :, 0], cxy[:, :, 3] - cxy[:, :, 0]], 2)                # (N,F,2 axes,2)
            ax = ax / ax.norm(dim=3, keepdim=True).clamp(min=1e-6)
            for i in range(F):
                for j in range(i + 1, F):
                    A = torch.cat([ax[:, i], ax[:, j]], 1)                                               # (N,4,2)
                    pi = cxy[:, i] @ A.transpose(1, 2); pj = cxy[:, j] @ A.transpose(1, 2)               # (N,4 corners,4 axes)
                    sep = torch.maximum(pj.min(1).values - pi.max(1).values, pi.min(1).values - pj.max(1).values).max(1).values
                    sole_gap = torch.minimum(sole_gap, sep)
        r['sole_gap'] = (R.get('sole_gap', 0.05) - sole_gap).clamp(0, 0.5)
        r['cop_margin'] = (R.get('cop_target', 0.05) - zmp_margin).clamp(0, R.get('cop_cap', 0.5))
        r['swing'] = (swing.float() * (1.0 - (zerr.abs() / self.clear).clamp(0, 1))).sum(1)          # linear: a gradient from the ground up
        r['unsched_air'] = ((~swing) & ~contact).float().sum(1)
        low = (feet[:, :, 2] < self.foot_z0 + 0.06) & ~contact
        r['touchdown'] = (low.float() * fvel[:, :, 2].clamp(max=0) ** 2).sum(1)
        if 'ankle_low' in R['weights']:                               # the lower-leg link lying so flat that its ankle end reaches the ground beside the foot
            fb = self.xpos[:, self.foot_bodies, 2]
            z_end = fb + R.get('ankle_frac', 0.86) * (feet[:, :, 2] - fb)
            r['ankle_low'] = ((R.get('ankle_clear', 0.09) - z_end).clamp(min=0) / 0.035).clamp(max=1.0).sum(1)
        r['com_margin'] = (R['margin_target'] - margin).clamp(0, 0.6)
        r['pose'] = (self.jpos ** 2).sum(1) * (~active).float()
        r['stand_still'] = ((self.lin_b[:, :2] ** 2).sum(1) + self.ang_b[:, 2] ** 2) * (~active).float()
        tilt = self.grav_b[:, 2] > -math.cos(math.radians(e['max_tilt_deg']))
        knee_low = self.xpos[:, 2:, 2].min(1).values < e['min_body_z']
        fell = tilt | (self.qpos[:, 2] < e['min_hull_z']) | knee_low | bad
        r['fall'] = fell.float()
        rew = torch.zeros(N, device=self.device)
        for name, w in R['weights'].items():
            rew = rew + w * torch.nan_to_num(r[name], nan=0.0, posinf=1e4).clamp(max=1e4) * (1.0 if name == 'fall' else dt)
        if R.get('clip_positive', False):
            rew = rew.clamp(min=0.0) + R['weights']['fall'] * r['fall']
        timeout = self.t >= self.max_len
        done = fell | timeout
        self.extras = dict(time_outs=timeout & ~fell, terms={k_: v_.mean() for k_, v_ in r.items()},
                           stats=dict(margin=margin, contact=contact, com=com, feet=feet, fvel=fvel, swing=swing, ndown=ndown, corners=cor, zmp=zmp, sole_gap=sole_gap,
                                      zmp_margin=zmp_margin, sched_margin=sched_margin, slip_v=(cd * cvel[..., :2].norm(dim=3)).sum(2) / ndown.clamp(min=1),
                                      out_frac=(margin < 0).float().mean(), fall_rate=fell.float().mean() / dt,
                                      slip_speed=(cd * cvel[..., :2].norm(dim=3)).sum() / cd.sum().clamp(min=1),
                                      nan=bad.sum(), cmd_scale=torch.tensor(self.cmd_scale), speed=self.vel_ema[:, :2].norm(dim=1).mean(),
                                      speed_top=torch.quantile(self.vel_ema[:, :2].norm(dim=1), 0.95)))
        # clock, commands, pushes
        self.phase = (self.phase + dt / self.period * self.rate * active.float()) % 1.0
        cur = self.cfg['commands'].get('curriculum')
        if cur and not self.eval_mode:                               # raise the commanded speeds while they are being reached
            big = (cn > 0.6 * cn.max().clamp(min=1e-6)).float()
            self._cur_sum = self._cur_sum + ((along / cn.clamp(min=1e-6)) * big).sum(); self._cur_cnt = self._cur_cnt + big.sum()
            self._cur_fall = self._cur_fall + fell.float().mean() / dt; self._cur_n += 1
            if self._cur_n >= int(cur.get('every', 48)):             # the only read-back, once per `every` steps
                ratio = float(self._cur_sum) / max(float(self._cur_cnt), 1.0)
                if ratio > cur.get('up', 0.8) and float(self._cur_fall) / self._cur_n < cur.get('max_falls', 0.02):
                    self.cmd_scale = min(1.0, self.cmd_scale + cur.get('step', 0.01))
                self._cur_n = 0; self._cur_sum = 0.0; self._cur_cnt = 0.0; self._cur_fall = 0.0
        if not self.eval_mode:
            self.cmd_t = self.cmd_t - dt
            self._sample_cmd(self.cmd_t <= 0)
            rz = self.cfg['randomise']
            self.push_t = self.push_t - dt
            pm = self.push_t <= 0
            n = self.N
            ang = self.rand(n, lo=-math.pi, hi=math.pi)
            f = self.rand(n, lo=0.0, hi=self.push_imp) / rz['push_seconds']
            self.push_f = torch.where(pm[:, None], torch.stack([f * torch.cos(ang), f * torch.sin(ang), torch.zeros_like(f)], 1), self.push_f)
            self.push_left = torch.where(pm, torch.full_like(self.push_left, rz['push_seconds']), self.push_left)
            self.push_t = torch.where(pm, self.rand(n, lo=rz['push_interval'][0], hi=rz['push_interval'][1]), self.push_t)
        # worlds whose state went non-finite: clear the solver's data too. Checked every 8 steps (a read-back); until
        # then such a world is reset every step by `done`.
        self._bad = self._bad | bad
        self._bad_n += 1
        if self._bad_n >= (1 if self.eval_mode else 8):
            if bool(self._bad.any()):
                mask = wp.from_torch(self._bad.to(torch.int32).contiguous(), dtype=wp.int32)
                mjw.reset_data(self.wm, self.wd, mask)
                done = done | self._bad
            self._bad = torch.zeros_like(self._bad); self._bad_n = 0
        self.reset_mask(done)
        self._refresh()
        return self.obs(), rew, done, self.extras
