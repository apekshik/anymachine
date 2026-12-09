"""Checks of an exported model, with numbers.   python export/check_robot.py <robot> [--no-render]

Writes model/<robot>/<robot>_checks.json and export/checks/<robot>_poses.png, prints a summary.
  mass      total mass and centre of mass against the notes (from the model info)
  fk        every simulated body and both foot points against the rig module's own forward kinematics (blender_dump.py)
            for the description's test poses, and against the armature in the .blend at frames of one of its actions
  stand     20 s under the model's own position servos from the "stand" keyframe: sag, tilt, torque share, fall or not
  one foot  two-legged machines: the best the joints allow for putting the centre of mass over one sole (the other
            foot lifted 5 cm), found by random search over the joint ranges; with and without a level hull
"""
import sys, os, json, math
import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from export_robot import load, Rig, joint_order


TILTS = (0.0, 5.0, 10.0, 20.0)      # hull tilt allowed in the one-foot search, degrees


def rotvec(Rm):
    c = (np.trace(Rm) - 1) / 2
    ang = math.acos(max(-1.0, min(1.0, c)))
    if ang < 1e-9:
        return np.zeros(3)
    v = np.array([Rm[2, 1] - Rm[1, 2], Rm[0, 2] - Rm[2, 0], Rm[1, 0] - Rm[0, 1]]) / (2 * math.sin(ang))
    return v * ang


def quat_of(Rm):
    q = np.zeros(4); mujoco.mju_mat2Quat(q, Rm.flatten()); return q


class Model:
    def __init__(self, robot):
        self.robot = robot
        self.desc, self.dump = load(robot)
        self.rig = Rig(self.desc, self.dump)
        self.m = mujoco.MjModel.from_xml_path(os.path.join(ROOT, 'model', robot, robot + '.xml'))
        self.d = mujoco.MjData(self.m)
        self.order = joint_order(self.rig)
        self.bid = {n: mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, n) for n in self.order}
        self.bid[self.rig.hull] = 1
        self.sid = {S: mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, 'foot.' + S) for S in self.rig.sides}
        self.cid = {S: [mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_SITE, 'sole.%s.%d' % (S, i)) for i in range(4)] for S in self.rig.sides}
        self.jq = {n: self.m.jnt_qposadr[mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in self.order}
        self.restR = {n: self.rig.rest[n][:3, :3] for n in self.rig.sim}
        self.dz = np.array([0, 0, json.load(open(os.path.join(ROOT, 'model', robot, robot + '_model_info.json')))['ground_offset_z']])

    def set_pose(self, joints_rad, hull_pos=None, hull_R=None):
        m, d, rig = self.m, self.d, self.rig
        d.qpos[:] = m.qpos0
        if hull_pos is not None:
            d.qpos[0:3] = hull_pos
        if hull_R is not None:
            d.qpos[3:7] = quat_of(hull_R)
        for n in self.order:
            b = rig.base(n)
            if b in rig.coupled:
                drv, ratio = rig.coupled[b]
                v = ratio * joints_rad.get(drv + '.' + rig.side(n), 0.0)
            else:
                v = joints_rad.get(n, 0.0)
            d.qpos[self.jq[n]] = v
        mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)

    def compare(self, W):
        """Largest position and orientation error of the simulated bodies and the foot points against rig frames W."""
        d, rig = self.d, self.rig
        per = {}
        for n in rig.sim:
            Wn = np.array(W[n])
            Rt = Wn[:3, :3] @ self.restR[n].T
            e = 1000 * np.linalg.norm(d.xpos[self.bid[n]] - self.dz - Wn[:3, 3])
            a = math.degrees(np.linalg.norm(rotvec(d.xmat[self.bid[n]].reshape(3, 3).T @ Rt)))
            b = rig.base(n) if n != rig.hull else 'hull'
            per[b] = (max(per.get(b, (0, 0))[0], e), max(per.get(b, (0, 0))[1], a))
        feet = {}
        fb = self.desc['foot']['body']
        for S in rig.sides:
            n = fb + '.' + S
            Wn = np.array(W[n]); Rt = Wn[:3, :3] @ self.restR[n].T
            truth = Wn[:3, 3] + Rt @ self.m.site_pos[self.sid[S]]
            feet[S] = 1000 * float(np.linalg.norm(d.site_xpos[self.sid[S]] - self.dz - truth))
        return per, feet


def check_fk(M):
    rig = M.rig
    out = []
    for p in M.dump['fk']:
        q = {n: math.radians(p['pose'].get(rig.key(n), 0.0)) for n in M.order}
        M.set_pose(q)
        per, feet = M.compare(p['W'])
        row = dict(pose=p['name'], joints_deg=p['pose'], body_err_mm=max(v[0] for v in per.values()), body_rot_err_deg=max(v[1] for v in per.values()),
                   foot_err_mm=feet, foot_pos={S: M.d.site_xpos[M.sid[S]].round(4).tolist() for S in rig.sides})
        sd = p.get('solve_direct')
        if sd is not None:
            # the bake direction: hull pose from the rig's state (px, py, pz, yaw, pitch, roll) and the joint values go
            # through the rig's whole solve() with its foot solver switched off; the simulator must land on the same frames
            if sd['W'] is None:
                row['solve_direct'] = dict(error=sd['error'])
            else:
                hp = p['hull_pose']
                cz, sz = math.cos(math.radians(hp.get('yaw', 0))), math.sin(math.radians(hp.get('yaw', 0)))
                cy, sy = math.cos(math.radians(hp.get('pitch', 0))), math.sin(math.radians(hp.get('pitch', 0)))
                cx, sx = math.cos(math.radians(hp.get('roll', 0))), math.sin(math.radians(hp.get('roll', 0)))
                Rh = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]) @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]) @ np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
                pos = rig.origin(rig.hull) + np.array([hp.get('px', 0), hp.get('py', 0), hp.get('pz', 0)]) + M.dz
                M.set_pose(q, hull_pos=pos, hull_R=Rh)
                per2, feet2 = M.compare(sd['W'])
                row['solve_direct'] = dict(hull_pose=hp, body_err_mm=max(v[0] for v in per2.values()), body_rot_err_deg=max(v[1] for v in per2.values()), foot_err_mm=feet2)
        out.append(row)
    return out


def check_frames(M):
    """The armature in the .blend at frames of an action: read the joint angles off the bone frames, set them in the
    simulator, compare where everything ends up. A sliding strut in the rig (not simulated) shows as foot error."""
    rig = M.rig
    out = []
    for fr in M.dump['frames']:
        W = {n: np.array(v) for n, v in fr['W'].items()}
        Rw = {n: W[n][:3, :3] @ M.restR[n].T for n in rig.sim}
        q, off = {}, 0.0
        for n in M.order:
            p = rig.sim_parent(n)
            rv = rotvec(Rw[p].T @ Rw[n])
            a = rig.axis(n)
            q[n] = float(rv.dot(a))
            off = max(off, math.degrees(np.linalg.norm(rv - a * q[n])))
        coup = 0.0
        for b, (drv, ratio) in rig.coupled.items():
            for S in rig.sides:
                coup = max(coup, abs(math.degrees(q[b + '.' + S] - ratio * q[drv + '.' + S])))
        lim = 0.0
        for n in M.order:
            lo, hi = rig.limit(n)
            lim = max(lim, lo - math.degrees(q[n]), math.degrees(q[n]) - hi)
        M.set_pose(q, hull_pos=W[rig.hull][:3, 3] + M.dz, hull_R=Rw[rig.hull])
        per, feet = M.compare(fr['W'])
        slide = {}
        for sb in M.desc.get('slide_bones', []):
            for S in rig.sides:
                n = sb + '.' + S
                Wn = W[n]; par = rig.parent(n)
                Wp = W[par] if par in W else None
                if Wp is not None:
                    loc0 = np.linalg.inv(rig.rest[par]) @ rig.rest[n]
                    slide[n] = 1000 * float(np.linalg.norm((np.linalg.inv(Wp) @ Wn)[:3, 3] - loc0[:3, 3]))
        out.append(dict(action=fr['action'], frame=fr['frame'], joints_deg={n: round(math.degrees(v), 2) for n, v in q.items()},
                        off_axis_deg=off, coupling_err_deg=coup, beyond_limit_deg=max(lim, 0.0),
                        body_err_mm={k: round(float(v[0]), 3) for k, v in per.items()}, foot_err_mm=feet, rig_slide_mm=slide))
    return out


def check_stand(M, seconds=20.0):
    m, d = M.m, M.d
    mujoco.mj_resetDataKeyframe(m, d, 0)
    d.ctrl[:] = m.key_ctrl[0]
    mujoco.mj_forward(m, d)
    z0 = d.qpos[2]; xy0 = d.qpos[:2].copy()
    powered = np.array([m.actuator_gainprm[i, 0] != 1.0 for i in range(m.nu)])
    peak = 0.0; fell = None; log = []
    n = int(seconds / m.opt.timestep)
    for i in range(n):
        mujoco.mj_step(m, d)
        tilt = math.degrees(2 * math.acos(min(1.0, abs(d.qpos[3]))))
        if i > 240:
            peak = max(peak, float(np.max(np.abs(d.actuator_force[powered]) / m.actuator_forcerange[powered, 1])))
        if fell is None and (tilt > 30 or d.qpos[2] < 0.6 * z0 or not np.isfinite(d.qpos).all()):
            fell = round((i + 1) * m.opt.timestep, 2); break
        if i % 480 == 479:
            log.append((float(d.qpos[2]), tilt))
    frac = np.abs(d.actuator_force[powered]) / m.actuator_forcerange[powered, 1]
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(m.nu)]
    worst = names[int(np.flatnonzero(powered)[int(np.argmax(frac))])]
    com = d.subtree_com[1]
    return dict(seconds=seconds, fell_at_s=fell, sag_mm=1000 * float(z0 - d.qpos[2]), tilt_deg=math.degrees(2 * math.acos(min(1.0, abs(d.qpos[3])))),
                drift_xy_mm=1000 * float(np.linalg.norm(d.qpos[:2] - xy0)), drift_10_to_20s_mm=(1000 * abs(log[-1][0] - log[9][0]) if len(log) >= 20 else None),
                torque_fraction_end=float(frac.max()), torque_fraction_peak=peak, worst_joint=worst,
                joint_err_deg_max=float(np.degrees(np.abs(d.qpos[7:] - m.key_qpos[0][7:]).max())),
                com_xy=[float(com[0]), float(com[1])], ncon=int(d.ncon))


def support_info(M):
    """Rest pose: centre of mass against the two soles' outline (both feet down)."""
    M.set_pose({})
    d = M.d
    com = d.subtree_com[1]
    pts = np.array([d.site_xpos[i][:2] for S in M.rig.sides for i in M.cid[S]])
    return dict(com_xy=[float(com[0]), float(com[1])], x_range=[float(pts[:, 0].min()), float(pts[:, 0].max())], y_range=[float(pts[:, 1].min()), float(pts[:, 1].max())],
                margin_x_m=float(min(com[0] - pts[:, 0].min(), pts[:, 0].max() - com[0])), margin_y_m=float(min(com[1] - pts[:, 1].min(), pts[:, 1].max() - com[1])))


def one_foot(M, stance, max_tilt_deg=None, iters=6000, restarts=6, seed=0, clearance=0.05):
    """Best signed margin (m, + inside) of the centre of mass over the stance sole, joints within their ranges, the
    other sole at least `clearance` above the ground and beside the stance sole, optionally with the hull within
    max_tilt_deg of level. The stance sole is flat on the ground. Legs may pass through each other (not checked)."""
    m, d, rig = M.m, M.d, M.rig
    rng = np.random.default_rng(seed)
    free = [n for n in M.order if rig.base(n) not in rig.coupled]
    lo = np.radians([rig.limit(n)[0] for n in free]); hi = np.radians([rig.limit(n)[1] for n in free])
    other = [S for S in rig.sides if S != stance][0]
    fbs = M.bid[M.desc['foot']['body'] + '.' + stance]
    geom = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, 'foot.' + stance)
    hx, hy = m.geom_size[geom][0], m.geom_size[geom][1]
    sgn = 1.0 if rig.origin(M.desc['foot']['body'] + '.' + stance)[1] > 0 else -1.0

    def ev(qv):
        M.set_pose(dict(zip(free, qv)))
        Rf = d.xmat[fbs].reshape(3, 3); pf = d.site_xpos[M.sid[stance]]
        c = Rf.T @ (d.subtree_com[1] - pf)
        dx, dy = abs(c[0]) - hx, abs(c[1]) - hy
        marg = -max(dx, dy) if (dx <= 0 and dy <= 0) else -math.hypot(max(dx, 0), max(dy, 0))
        pen = 0.0
        zs = [(Rf.T @ (d.site_xpos[i] - pf))[2] for i in M.cid[other]]
        pen += max(0.0, clearance - min(zs))
        so = Rf.T @ (d.site_xpos[M.sid[other]] - pf)
        pen += max(0.0, (2 * hy + 0.05) - sgn * (-so[1]))             # the lifted sole stays on its own side, clear of the stance sole
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, (Rf.T @ d.xmat[1].reshape(3, 3))[2, 2]))))
        if max_tilt_deg is not None:
            pen += max(0.0, math.radians(tilt - max_tilt_deg))
        return marg - 10.0 * pen, marg, pen, tilt, c

    best = None
    for r in range(restarts):
        q = np.zeros(len(free)) if r == 0 else np.clip(rng.normal(0, 0.15, len(free)), lo, hi)
        q = np.clip(q, lo, hi)
        f = ev(q)
        sig = 0.15
        for it in range(iters):
            q2 = np.clip(q + rng.normal(0, sig, len(free)) * (rng.random(len(free)) < 0.4), lo, hi)
            f2 = ev(q2)
            if f2[0] > f[0]:
                q, f = q2, f2
            if it % 500 == 499:
                sig = max(0.004, sig * 0.6)
        if best is None or f[0] > best[1][0]:
            best = (q.copy(), f)
    q, f = best
    return dict(stance=stance, margin_m=float(f[1]), constraint_violation=float(f[2]), hull_tilt_deg=float(f[3]), com_in_foot_frame=[float(v) for v in f[4]],
                sole_half_size=[float(hx), float(hy)], joints_deg={n: round(math.degrees(v), 1) for n, v in zip(free, q)},
                at_limit=[n for n, v, a, b in zip(free, q, lo, hi) if v - a < 1e-3 or b - v < 1e-3]), dict(zip(free, q))


def render(M, stand_qpos, onefoot_q, path):
    import imageio
    m, d, rig = M.m, M.d, M.rig
    H = float(rig.origin(rig.hull)[2])
    r = mujoco.Renderer(m, 480, 640)
    mujoco.mj_resetData(m, d); mujoco.mj_forward(m, d)
    top = max(float(d.geom_xpos[i][2] + (m.geom_size[i][2] if m.geom_type[i] == mujoco.mjtGeom.mjGEOM_BOX else 0.0)) for i in range(1, m.ngeom))
    cam = mujoco.MjvCamera(); cam.distance = 1.9 * top + 1.5; cam.elevation = -12
    opt = mujoco.MjvOption(); opt.sitegroup[0] = 1
    ims, labels = [], []

    def shot(label, az, joints=None, qpos=None, drop=True, elev=-12):
        if qpos is not None:
            d.qpos[:] = qpos; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
        else:
            M.set_pose(joints or {})
        cam.azimuth = az; cam.elevation = elev
        cam.lookat[:] = (d.qpos[0], d.qpos[1], 0.45 * top)
        r.update_scene(d, cam, opt); ims.append(r.render().copy()); labels.append(label)

    L = rig.sides[0]
    shot('rest, from the front', 180)
    shot('rest, from the left side', 90)
    for b in M.desc['leg_chain']:
        if b in rig.coupled:
            continue
        n = b + '.' + L
        lo, hi = rig.limit(n)
        ang = 0.6 * hi if hi > -lo else 0.6 * lo
        ax = rig.axis(n)
        az = 180 if abs(ax[0]) > 0.7 else (90 if abs(ax[1]) > 0.7 else 90)
        shot('%s %+.0f deg' % (n, ang), az, {n: math.radians(ang)}, elev=(-60 if abs(ax[2]) > 0.7 else -12))
    shot('after the 20 s stand', 135, qpos=stand_qpos)
    if onefoot_q is not None:
        # put the stance sole flat on the ground for the picture
        M.set_pose(onefoot_q[1])
        S = onefoot_q[0]
        fb = M.bid[M.desc['foot']['body'] + '.' + S]
        Rf = d.xmat[fb].reshape(3, 3).copy(); pf = d.site_xpos[M.sid[S]].copy()
        hp = Rf.T @ (d.qpos[0:3] - pf)
        M.set_pose(onefoot_q[1], hull_pos=hp, hull_R=Rf.T)
        q = d.qpos.copy()
        shot('best one-foot pose (%s), front' % S, 180, qpos=q)
        shot('best one-foot pose (%s), side' % S, 90, qpos=q)
    while len(ims) % 4:
        ims.append(np.zeros_like(ims[0]))
    rows = [np.hstack(ims[i:i + 4]) for i in range(0, len(ims), 4)]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    imageio.imwrite(path, np.vstack(rows))
    return labels


def main(robot, do_render=True):
    M = Model(robot)
    info = json.load(open(os.path.join(ROOT, 'model', robot, robot + '_model_info.json')))
    res = dict(robot=robot, commit=M.desc['commit'])
    res['mass'] = dict(total_kg=info['total_kg'], ref_total_kg=info['ref_total_kg'], error_pct=info['mass_error_pct'], com=info['com_rest'], ref_com=info['ref_com'],
                       com_error_mm=[1000 * v for v in info['com_error_m']])
    res['joints'] = dict(hinges=info['njoint_hinge'], actuators=info['nu'], powered=sum(1 for j in info['joints'].values() if not j['drive'].startswith('coupled')))
    res['armature_rest_vs_rig_mm'] = M.dump['arm_rest']
    res['fk_vs_rig'] = check_fk(M)
    res['fk_vs_blend_action'] = check_frames(M)
    res['support_rest'] = support_info(M)
    res['stand'] = check_stand(M)
    stand_q = M.d.qpos.copy()
    of = None
    if len(M.rig.sides) == 2:
        res['one_foot'] = {}
        for S in M.rig.sides:
            res['one_foot'][S] = {}
            for k, tl in enumerate(TILTS):
                a, qa = one_foot(M, S, max_tilt_deg=tl, seed=k)
                res['one_foot'][S]['hull_tilt_max_%g' % tl] = a
                if of is None and tl == 5.0:
                    of = (S, qa)
    if do_render:
        res['render'] = dict(file=os.path.join(HERE, 'checks', robot + '_poses.png'), frames=render(M, stand_q, of, os.path.join(HERE, 'checks', robot + '_poses.png')))
    json.dump(res, open(os.path.join(ROOT, 'model', robot, robot + '_checks.json'), 'w'), indent=1)
    print('== %s (commit %s)' % (robot, M.desc['commit']))
    print('mass %.0f kg vs %.0f (%+.1f %%); com error mm %s' % (info['total_kg'], info['ref_total_kg'], info['mass_error_pct'], np.round(res['mass']['com_error_mm'], 0)))
    print('hinges %d, actuators %d (powered %d)' % (res['joints']['hinges'], res['joints']['actuators'], res['joints']['powered']))
    for p in res['fk_vs_rig']:
        print('fk vs rig  %-12s bodies %.3f mm, %.4f deg; feet %s mm' % (p['pose'], p['body_err_mm'], p['body_rot_err_deg'], {k: round(v, 3) for k, v in p['foot_err_mm'].items()}))
        sd = p.get('solve_direct')
        if sd:
            print('   rig solve() with the foot solver off, hull moved and turned: %s' % (sd['error'] if 'error' in sd else 'bodies %.3f mm, %.4f deg; feet %s mm' % (
                sd['body_err_mm'], sd['body_rot_err_deg'], {k: round(v, 3) for k, v in sd['foot_err_mm'].items()})))
    for p in res['fk_vs_blend_action']:
        print('fk vs .blend %s f%d: bodies %s mm; feet %s mm; off-axis %.3f deg, coupling %.3f deg, beyond limit %.2f deg; rig slide %s' % (
            p['action'], p['frame'], {k: round(float(v), 2) for k, v in p['body_err_mm'].items()}, {k: round(v, 2) for k, v in p['foot_err_mm'].items()},
            p['off_axis_deg'], p['coupling_err_deg'], p['beyond_limit_deg'], {k: round(v, 1) for k, v in p['rig_slide_mm'].items()}))
    s = res['support_rest']
    print('rest support: com margin fore-aft %.3f m, sideways %.3f m' % (s['margin_x_m'], s['margin_y_m']))
    s = res['stand']
    print('stand 20 s: fell %s, sag %.1f mm, tilt %.2f deg, drift %.1f mm, torque share end %.2f peak %.2f (%s), joint error %.2f deg' % (
        s['fell_at_s'], s['sag_mm'], s['tilt_deg'], s['drift_xy_mm'], s['torque_fraction_end'], s['torque_fraction_peak'], s['worst_joint'], s['joint_err_deg_max']))
    for S, o in res.get('one_foot', {}).items():
        print('one foot %s: best margin of the centre of mass over the sole (m, + inside; sole half size %s) by allowed hull tilt: %s' % (
            S, np.round(o['hull_tilt_max_5']['sole_half_size'], 2), ', '.join('%g deg: %+.3f' % (tl, o['hull_tilt_max_%g' % tl]['margin_m']) for tl in TILTS)))
    return res


if __name__ == '__main__':
    main(sys.argv[1], do_render='--no-render' not in sys.argv)
