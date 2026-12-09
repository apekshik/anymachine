"""Bake recorded simulator rollouts of one walker onto a COPY of its .blend, with planted soles pinned. bake_redstar.py
made general for the other four machines (snowwalker, gunwalker, twincab, pipebot). Run in Blender:

    blender -b multi/bake/<robot>_rl.blend --python multi/bake/bake_walker.py -- <robot> <clip> [<clip> ...]
            [--no-lock] [--no-key] [--rollouts <dir>]

Reads multi/export/robots/<robot>.json (hull bone, sides, leg chain, coupled joints, foot body),
multi/model/<robot>/<robot>_model_info.json (joint names, limits, sole rectangles) and
multi/runs/<robot>/final/rollouts/<clip>.npz. Writes the actions A_RL_<Clip> into the open .blend (saved in place) and
the numbers to multi/bake/bake_metrics_<robot>.json.

The rig maths are the robot's own: the head of its build script (everything before the scene is cleared: curves, the
build's "pass 1" that sizes cylinders and hose lengths, _finish_rest) is executed as written, from the copy of the
scripts named in SRC. Then the foot solver is switched off (R._leg_ik = no-op), the simulator's hull pose and hinge
values go into the rig state by name, and R.solve does cylinders, tie rods, hoses.

Foot lock: stance = all four sole corners down (ndown == 4) or more than 2 % of the weight on the sole (contact_sim).
'Flat' = ndown == 4 and every corner within FLAT_TOL of the ground in the simulator.
For each planted stretch the sole centre is pinned at one point (mean of the simulated positions, moved if the leg
cannot reach it). While flat the sole is held flat at ground height; around that it blends to
the simulated height and tilt over BLEND_FRAMES frames (the sole rolls on and off), lifted until no corner is under
the ground. A leg with a vertical-axis joint (pipebot's turntable) also holds the sole's heading; legs without one
(snowwalker, gunwalker, twincab: five independent joints) cannot, their heading is left as it comes. The leg is solved
to that pose from the simulator's angles inside the joint limits; a joint slaved by a tie rod is set to ratio x driver.
A loaded sole that the simulator slides faster than SKID per frame is a skid and is not pinned.
"""
import bpy, sys, os, json, math, time
import numpy as np
from math import sin, cos, atan2, asin, radians, degrees, pi
from mathutils import Vector, Matrix

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
MULTI = os.path.dirname(HERE)
ROOT = os.path.dirname(MULTI)
ARGS = sys.argv[sys.argv.index('--') + 1:]
opt = lambda k, d=None: ARGS[ARGS.index(k) + 1] if k in ARGS else d
_pos = [a for i, a in enumerate(ARGS) if not a.startswith('--') and (i == 0 or ARGS[i - 1] != '--rollouts')]
ROBOT, CLIPS = _pos[0], _pos[1:]
LOCK = '--no-lock' not in ARGS
KEY = '--no-key' not in ARGS
SRCS = {'snowwalker': os.path.join(HERE, 'src', 'snowwalker'),            # 49f96ca: the painted .blend's own scripts (rig = c8d7f96)
        'gunwalker': os.path.join(ROOT, 'export', 'src', 'gunwalker'),
        'twincab': os.path.join(ROOT, 'export', 'src', 'twincab'),
        'pipebot': os.path.join(MULTI, 'export', 'src', 'pipebot')}
SRC = SRCS[ROBOT]
DESC = json.load(open(os.path.join(MULTI, 'export', 'robots', ROBOT + '.json')))
INFO = json.load(open(os.path.join(MULTI, 'model', ROBOT, ROBOT + '_model_info.json')))
RDIR = os.path.abspath(opt('--rollouts', os.path.join(MULTI, 'runs', ROBOT, 'final', 'rollouts')))
METRICS = os.path.join(HERE, 'bake_metrics_%s.json' % ROBOT)
BLEND_FRAMES = 5
SKID = 0.012                                       # m per frame (0.29 m/s)
FLAT_TOL = 0.004                                   # m: a sole is 'flat' while all four corners are within this of the ground
ROT_W = 0.5
SWAY_OMEGA = {'pipebot': (4.5, 0.6)}.get(ROBOT, (5.5, 0.7))
T0 = time.time()
log = lambda *a: print('[bake %6.1fs]' % (time.time() - T0), *a, flush=True)

# ------------------------------------------------------------------------------ the build's own head (pass 1)
_build = os.path.join(SRC, 'build_%s.py' % ROBOT)
_src = open(_build, encoding='utf-8').read()
_cut = _src.index('bpy.ops.wm.read_factory_settings')
_head = _src[:_src.rfind('\n', 0, _cut)]
NS = {'__file__': _build, '__name__': 'build_head'}
_argv = sys.argv
sys.argv = _argv[:_argv.index('--') + 1]
exec(compile(_head, _build, 'exec'), NS)
sys.argv = _argv
R = NS['R']
import bl_lines
W1 = NS['W1']
_rest_lines = {k: d['rest_pts'] for k, d in R.LINES.items()}
BUILD_WARN = sorted(R.WARN)
R.WARN.clear()
log('rig maths ready:', len(R.ORDER), 'bones,', len(R.LINES), 'lines,', len(R.CYL), 'cylinders; build warnings', BUILD_WARN)

ARM = next(o for o in bpy.data.objects if o.type == 'ARMATURE')
AW = ARM.matrix_world.copy()
AWn = np.array(AW, dtype=float)
AWi = np.linalg.inv(AWn)
def _rest_diff():
    """Largest difference between each rig rest frame and the armature's rest bone in the .blend (whole matrix, m)."""
    return {b: float(np.abs(np.array(ARM.data.bones[b].matrix_local, dtype=float) - np.array(R.REST[b], dtype=float)).max()) for b in R.ORDER if b in ARM.data.bones}


# A build may move rest frames after its pass 1, inside its part scripts (gunwalker: the hatch and the two beacons,
# gw_parts.py). Those are taken from the .blend, which the build wrote with the final frames, and the derived tables
# are made again as the build does.
_d0 = _rest_diff()
REST_FROM_BLEND = sorted(b for b, v in _d0.items() if v > 1e-5 and not b.startswith(('cyl_', 'ln_')))
if REST_FROM_BLEND:
    for b in REST_FROM_BLEND:
        R.REST[b] = ARM.data.bones[b].matrix_local.copy()
    R._finish_rest()
    _rest_lines = {k: d['rest_pts'] for k, d in R.LINES.items()}
_d1 = _rest_diff()
worst = max((v, b) for b, v in _d1.items())
missing = [b for b in R.ORDER if b not in ARM.data.bones]
extra = [b.name for b in ARM.data.bones if b.name not in R.REST]
log('rest check (whole matrix): worst bone %.4f mm (%s) before taking %d rest frames from the .blend %s; after: %.4f mm (%s); rig bones missing in the .blend %d; .blend bones not in the rig %d; armature object at %s'
    % (max(_d0.values()) * 1000, max(_d0, key=_d0.get), len(REST_FROM_BLEND), REST_FROM_BLEND, worst[0] * 1000, worst[1], len(missing), len(extra), [round(v, 4) for v in AW.to_translation()]))

# ------------------------------------------------------------------------------ direct drive
R._leg_ik = lambda st, P: None
DT = 1.0 / R.FPS
SIDES = list(DESC['sides'])
CHAIN = list(DESC['leg_chain'])                                 # the simulated hinges of one leg, hull to foot
HULL = DESC['hull_bone']
FOOT = DESC['foot']['body']
COUPLED = DESC.get('coupled', {})
REST_HULL = R.REST[HULL].to_translation()
JLIM = {n: np.radians(np.array(INFO['joints'][n]['range_deg'], dtype=float)) for n in INFO['joints']}
mism = []
for S in SIDES:
    for b in CHAIN:
        n_ = b + '.' + S
        if n_ not in R.JOINT or R.JOINT[n_] is None:
            mism.append('%s: no such jointed bone in the rig' % n_); continue
        if n_ not in INFO['joints']:
            mism.append('%s: not in the model info' % n_); continue
        ax, key, kind = R.JOINT[n_]
        if kind != 'r' or key != INFO['joints'][n_]['rig_state_key']:
            mism.append('%s: rig joint %s differs from the model (%s)' % (n_, R.JOINT[n_], INFO['joints'][n_]['rig_state_key']))
        want = INFO['joints'][n_]['axis']
        if abs(want['XYZ'.index(ax)]) < 0.999:
            mism.append('%s: rig axis %s, model axis %s' % (n_, ax, want))
_legb = [HULL] + [b + '.' + S for S in SIDES for b in CHAIN]
if max(_d1[b] for b in _legb) > 1e-4 or any(b in REST_FROM_BLEND for b in _legb):
    mism.append('rest frames of the simulated bones differ between the rig scripts and the .blend: %s' % {b: round(_d0[b] * 1000, 3) for b in _legb if _d0[b] > 1e-5})
if mism:
    log('JOINT MISMATCH, stopping:', mism)
    json.dump(dict(joint_mismatch=mism), open(METRICS, 'w'), indent=1)
    sys.exit(3)

# the rig's own chain of bones from the hull to the foot body (it may hold bones the simulator does not have)
RCHAIN, SOLE_C, SOLE_K = {}, {}, {}
for S in SIDES:
    ch, b = [], FOOT + '.' + S
    while b != HULL:
        ch.append(b); b = R.PARENT[b]
    ch.reverse()
    RCHAIN[S] = [(b, np.array(R.LOC[b], dtype=float), (R.JOINT[b][0], CHAIN.index(b.rsplit('.', 1)[0])) if b.rsplit('.', 1)[0] in CHAIN else None) for b in ch]
    assert sorted(j[1] for _b, _l, j in RCHAIN[S] if j) == list(range(len(CHAIN))), RCHAIN[S]
    so = INFO['soles'][FOOT + '.' + S]
    o = np.array((AW @ R.REST[FOOT + '.' + S]).to_translation())
    SOLE_C[S] = np.array([(so['x'][0] + so['x'][1]) / 2, (so['y'][0] + so['y'][1]) / 2, so['z']]) - o
    SOLE_K[S] = np.array([[so['x'][a], so['y'][b_], so['z']] for a, b_ in ((0, 0), (1, 0), (1, 1), (0, 1))]) - o
FREE = [i for i, b in enumerate(CHAIN) if b not in COUPLED]
CMAT = np.zeros((len(CHAIN), len(FREE)))
for k, i in enumerate(FREE):
    CMAT[i, k] = 1.0
for b, (drv, ratio) in COUPLED.items():
    CMAT[CHAIN.index(b), FREE.index(CHAIN.index(drv))] = ratio
HAS_YAW = any(R.JOINT[b + '.' + SIDES[0]][0] == 'Z' for b in CHAIN)
ROW_W = np.array([1.0, 1.0, 0.15, 0.15, 0.15, 1.0 if HAS_YAW else 0.0])
GROUND_Z = min(INFO['soles'][FOOT + '.' + S]['z'] for S in SIDES) + float(INFO['ground_offset_z'])
log('legs %s, chain %s, slaved %s, heading pinned %s' % (SIDES, CHAIN, COUPLED, HAS_YAW))


def quat_R(q):
    w, x, y, z = [float(v) for v in q]
    n = math.sqrt(w * w + x * x + y * y + z * z); w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def zyx(Rm):
    return atan2(Rm[1, 0], Rm[0, 0]), -asin(max(-1.0, min(1.0, Rm[2, 0]))), atan2(Rm[2, 1], Rm[2, 2])


def _rot(axis, a):
    c, s_ = cos(a), sin(a); M = np.eye(4)
    i, j = {'X': (1, 2), 'Y': (2, 0), 'Z': (0, 1)}[axis]
    M[i, i] = c; M[j, j] = c; M[i, j] = -s_; M[j, i] = s_
    return M


def rz_ry_rx(h, p, r):
    return (_rot('Z', h) @ _rot('Y', p) @ _rot('X', r))[:3, :3]


def rotvec(Rm):
    c = (np.trace(Rm) - 1) / 2
    ang = math.acos(max(-1.0, min(1.0, c)))
    v = np.array([Rm[2, 1] - Rm[1, 2], Rm[0, 2] - Rm[2, 0], Rm[1, 0] - Rm[0, 1]])
    return v / 2 if ang < 1e-10 else v / (2 * sin(ang)) * ang


def hull_world(q):
    P = np.eye(4); P[:3, :3] = quat_R(q[3:7]); P[:3, 3] = [float(q[0]), float(q[1]), float(q[2])]
    return P


def base_pose():
    st = R.base_state()
    if ROBOT == 'pipebot':
        st = R.pose_arms(st)                                       # the arms as every moving action of the build carries them
    return st


def make_state(q, names, i):
    """Rig state for one qpos row: hull pose and the hinges from the simulator, the rest from the rig's base pose."""
    st = base_pose()
    Pw = hull_world(q)
    P = AWi @ Pw                                                   # in armature coordinates
    st['px'], st['py'], st['pz'] = P[0, 3] - REST_HULL.x, P[1, 3] - REST_HULL.y, P[2, 3] - REST_HULL.z
    st['yaw'], st['pitch'], st['roll'] = zyx(P[:3, :3])
    for j, n in enumerate(names):
        st[INFO['joints'][n]['rig_state_key']] = float(q[7 + j])
    for S in SIDES:
        if ROBOT in ('snowwalker', 'gunwalker'):
            st['strut_rod.' + S] = 0.0                             # the strut is rigid in the simulator
        if ROBOT == 'twincab':
            st['toe.' + S] = 0.0; st['heel.' + S] = 0.0            # the sprung pads are part of the rigid foot there
        if ROBOT == 'pipebot':
            st['track.' + S] = 0.0
    _derived(st)
    st['_Pw'] = Pw
    return st


def _derived(st):
    if ROBOT == 'pipebot':
        for S in SIDES:
            st['guide.' + S] = -0.5 * st['ankle.' + S]             # as pb_rig._leg_ik sets the hose guide arm


def leg_q(st, S):
    return np.array([st[INFO['joints'][b + '.' + S]['rig_state_key']] for b in CHAIN])


def sole_fk(Pw, S, q, jac=False):
    """Sole frame in world (origin at the sole centre, axes of the foot body) from the hull's world matrix and the
    leg's hinge values; with jac the 6 x n Jacobian for all hinges (rows: position, rotation x ROT_W)."""
    M = Pw
    ax = [None] * len(CHAIN); org = [None] * len(CHAIN)
    for b, loc, j in RCHAIN[S]:
        M = M @ loc
        if j:
            ax[j[1]] = M[:3, 'XYZ'.index(j[0])].copy(); org[j[1]] = M[:3, 3].copy()
            M = M @ _rot(j[0], q[j[1]])
    Ms = M.copy(); Ms[:3, 3] = M[:3, 3] + M[:3, :3] @ SOLE_C[S]
    if not jac:
        return Ms
    p = Ms[:3, 3]
    J = np.zeros((6, len(CHAIN)))
    for j in range(len(CHAIN)):
        J[:3, j] = np.cross(ax[j], p - org[j]); J[3:, j] = ROT_W * ax[j]
    return Ms, J


def corners_of(Ms, S):
    return (Ms[:3, :3] @ (SOLE_K[S] - SOLE_C[S]).T).T + Ms[:3, 3]


def leg_ik(Pw, S, q_sim, Mt, iters=60):
    """Hinge values near the simulator's that put the sole on the pose Mt: the independent hinges inside their limits
    (never clipped tighter than where the simulator itself held them), slaved hinges = ratio x driver."""
    lim = np.array([JLIM[CHAIN[i] + '.' + S] for i in FREE])
    u = np.array(q_sim, dtype=float)[FREE]
    lo_, hi_ = np.minimum(lim[:, 0], u), np.maximum(lim[:, 1], u)
    nf = len(FREE)

    def err(u_):
        Ms, J = sole_fk(Pw, S, CMAT @ u_, jac=True)
        return np.concatenate([Mt[:3, 3] - Ms[:3, 3], ROT_W * rotvec(Mt[:3, :3] @ Ms[:3, :3].T)]) * ROW_W, (J @ CMAT) * ROW_W[:, None]
    e, J = err(u)
    for _ in range(iters):
        if np.linalg.norm(e) < 1e-8:
            break
        free = np.ones(nf, bool); step = np.zeros(nf)
        for _inner in range(nf):
            step = np.zeros(nf)
            if not free.any():
                break
            step[free] = np.linalg.lstsq(J[:, free], e, rcond=1e-5)[0]
            out = free & (((u <= lo_ + 1e-12) & (step < 0)) | ((u >= hi_ - 1e-12) & (step > 0)))
            if not out.any():
                break
            free &= ~out
        big = np.abs(step).max()
        if big < 1e-11:
            break
        sc = min(1.0, 0.1 / big)
        for _half in range(6):
            u2 = np.clip(u + step * sc, lo_, hi_)
            e2, J2 = err(u2)
            if np.linalg.norm(e2) < np.linalg.norm(e) or sc < 0.02:
                break
            sc *= 0.5
        if np.linalg.norm(e2) >= np.linalg.norm(e):
            break
        u, e, J = u2, e2, J2
    Ms = sole_fk(Pw, S, CMAT @ u)
    dp = Mt[:3, 3] - Ms[:3, 3]; dr = rotvec(Mt[:3, :3] @ Ms[:3, :3].T)
    if not HAS_YAW:
        dr = dr.copy(); dr[2] = 0.0
    return CMAT @ u, float(np.linalg.norm(dp)), float(np.linalg.norm(dr)), float(np.linalg.norm(dp[:2]))


def _smooth(u):
    u = min(1.0, max(0.0, u))
    return u * u * (3 - 2 * u)


def runs_of(mask):
    runs, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]:
                j += 1
            runs.append((i, j)); i = j + 1
        else:
            i += 1
    return runs


def close_gaps(m):
    m = np.array(m, dtype=bool).copy()
    for i in range(1, len(m) - 1):
        if not m[i] and m[i - 1] and m[i + 1]:
            m[i] = True
    return m


def fade(pinned, off, n):
    for k in range(len(pinned) + 1):
        prev = pinned[k - 1] if k > 0 else None
        nxt = pinned[k] if k < len(pinned) else None
        i0 = prev[1] + 1 if prev else 0
        i1 = nxt[0] - 1 if nxt else n - 1
        if i1 < i0:
            continue
        d_out = off[prev[1]].copy() if prev else None
        d_in = off[nxt[0]].copy() if nxt else None
        L = i1 - i0 + 2
        for i in range(i0, i1 + 1):
            o = np.zeros(off.shape[1])
            if d_out is not None and d_in is not None and L < 2 * BLEND_FRAMES:
                u = _smooth((i - prev[1]) / L)
                o = (1 - u) * d_out + u * d_in
            else:
                if d_out is not None:
                    o = o + (1.0 - _smooth((i - prev[1]) / BLEND_FRAMES)) * d_out
                if d_in is not None:
                    o = o + (1.0 - _smooth((nxt[0] - i) / BLEND_FRAMES)) * d_in
            off[i] = o
    return off


def flat_weight(flat):
    """1 on the frames with all four corners down, falling to 0 over BLEND_FRAMES frames either side."""
    n = len(flat); idx = np.flatnonzero(flat)
    w = np.zeros(n)
    if len(idx):
        for i in range(n):
            w[i] = 1.0 - _smooth(np.abs(idx - i).min() / BLEND_FRAMES)
    return w


def sole_track(sts, S):
    Ms = [sole_fk(st['_Pw'], S, leg_q(st, S)) for st in sts]
    e = np.array([zyx(M[:3, :3]) for M in Ms])
    return Ms, np.array([M[:3, 3] for M in Ms]), np.unwrap(e[:, 0]), e[:, 1], e[:, 2]


def masks(z, sts):
    n = len(sts); order = [str(x) for x in z['foot_names']]
    out = {}
    for S in SIDES:
        k = order.index(S)
        flat = close_gaps(np.array(z['ndown'])[:n, k] == 4)
        load = np.array(z['contact_sim'], dtype=bool)[:n, k] if 'contact_sim' in z else flat
        stance = close_gaps(flat | load)
        Ms_, pos = sole_track(sts, S)[:2]
        # ndown counts a corner as down a few centimetres up, so a heel that is already rolling off still reads 4: the
        # sole is only held flat while the simulator itself has every corner on the ground
        kz = np.array([corners_of(M_, S)[:, 2] for M_ in Ms_]) - GROUND_Z
        flat = flat & close_gaps(kz.max(axis=1) < FLAT_TOL)
        d_ = np.linalg.norm(np.diff(pos[:, :2], axis=0), axis=1)
        sp = np.zeros(n); sp[1:] = d_; sp[:-1] = np.maximum(sp[:-1], d_)
        skid = stance & (sp > SKID)
        pin = stance & ~skid
        for a, b in runs_of(pin):
            if b == a and ((a > 0 and skid[a - 1]) or (a < n - 1 and skid[a + 1])):
                pin[a] = False; skid[a] = True
        out[S] = dict(flat=flat & stance, stance=stance, skid=skid, pin=pin)
    return out


def foot_lock(sts, MK, q_rec):
    """Pin planted soles. Changes the leg values in sts. q_rec[S]: the simulator's values (n, hinges). Returns numbers."""
    n = len(sts)
    info = dict(stances=0, pins_moved_for_reach=0, max_pin_offset_mm=0.0, max_heading_change_deg=0.0, max_joint_change_deg=0.0, max_joint_change_joint=None,
                max_joint_change_frame=None, mean_joint_change_deg=0.0, max_joint_change_per_joint_deg={},
                ik_residual_planted_max_mm=0.0, ik_residual_planted_horizontal_max_mm=0.0, ik_residual_air_horizontal_max_mm=0.0, ik_residual_planted_max_deg=0.0,
                ik_residual_air_max_mm=0.0, ik_residual_air_max_deg=0.0, raised_out_of_ground_max_mm=0.0, sim_past_limit_max_deg=0.0,
                sim_coupling_error_max_deg=0.0, frames_on_joint_stop=0, joints_on_stop={})
    allch = []
    for S in SIDES:
        qs = q_rec[S]
        Ps = [st['_Pw'] for st in sts]
        Ms, pos, head, pit, rol = sole_track(sts, S)
        m = MK[S]
        prun = runs_of(m['pin'])
        info['stances'] += len(prun)
        wf = flat_weight(m['flat'])
        for b, (drv, ratio) in COUPLED.items():
            info['sim_coupling_error_max_deg'] = max(info['sim_coupling_error_max_deg'], float(np.degrees(np.abs(qs[:, CHAIN.index(b)] - ratio * qs[:, CHAIN.index(drv)]).max())))

        def target(i, xy, h):
            Mt = np.eye(4)
            Mt[:3, :3] = rz_ry_rx(h, pit[i] * (1 - wf[i]), rol[i] * (1 - wf[i]))
            Mt[:3, 3] = [xy[0], xy[1], pos[i, 2] * (1 - wf[i]) + GROUND_Z * wf[i]]
            low = corners_of(Mt, S)[:, 2].min() - GROUND_Z
            if low < 0:
                Mt[2, 3] -= low
            return Mt, max(0.0, -low)
        off = np.zeros((n, 3))
        for a, b in prun:
            pin = np.array([pos[a:b + 1, 0].mean(), pos[a:b + 1, 1].mean()]); hp = float(head[a:b + 1].mean())
            best = None
            for _try in range(12):
                worst_r, wv = 0.0, None
                for i in range(a, b + 1):
                    Mt, _ = target(i, pin, hp if HAS_YAW else head[i])
                    q, _res, _rr, rxy = leg_ik(Ps[i], S, qs[i], Mt)
                    if rxy > worst_r:
                        worst_r, wv = rxy, sole_fk(Ps[i], S, q)[:3, 3] - Mt[:3, 3]
                if best is None or worst_r < best[0]:
                    best = (worst_r, pin.copy())
                if worst_r < 2e-5:
                    break
                info['pins_moved_for_reach'] += 1 if _try == 0 else 0
                pin = best[1] + wv[:2] * (1.02 if _try < 6 else 0.5)
            pin = best[1]
            off[a:b + 1, :2] = pin - pos[a:b + 1, :2]
            off[a:b + 1, 2] = (hp - head[a:b + 1]) if HAS_YAW else 0.0
        fade(prun, off, n)
        for i, st in enumerate(sts):
            Mt, up = target(i, pos[i, :2] + off[i, :2], head[i] + off[i, 2])
            q, res, rres, rxy = leg_ik(Ps[i], S, qs[i], Mt)
            for _lift in range(4):                                   # where a joint stop keeps the sole from the asked tilt, a corner can end under the ground: raise the foot
                low = corners_of(sole_fk(Ps[i], S, q), S)[:, 2].min() - GROUND_Z
                if low > -2e-4:
                    break
                Mt[2, 3] -= low; up += -low
                q, res, rres, rxy = leg_ik(Ps[i], S, qs[i], Mt)
            planted = bool(m['stance'][i])
            tag = 'planted' if planted else 'air'
            for key, v in (('ik_residual_%s_max_mm' % tag, res * 1000), ('ik_residual_%s_horizontal_max_mm' % tag, rxy * 1000), ('ik_residual_%s_max_deg' % tag, degrees(rres)),
                           ('raised_out_of_ground_max_mm', float(up) * 1000), ('max_pin_offset_mm', float(np.linalg.norm(Mt[:3, 3] - pos[i]) * 1000)),
                           ('max_heading_change_deg', abs(degrees(off[i, 2])))):
                info[key] = max(info[key], v)
            lim = np.array([JLIM[b + '.' + S] for b in CHAIN])
            fr_ = np.array([b not in COUPLED for b in CHAIN])
            info['sim_past_limit_max_deg'] = max(info['sim_past_limit_max_deg'], float(np.degrees(np.maximum(lim[:, 0] - qs[i], qs[i] - lim[:, 1])[fr_].max())))
            ch = np.degrees(np.abs(q - qs[i])); allch.append(ch)
            j = int(ch.argmax())
            if ch[j] > info['max_joint_change_deg']:
                info.update(max_joint_change_deg=float(ch[j]), max_joint_change_joint=CHAIN[j] + '.' + S, max_joint_change_frame=i + 1)
            stop = ((q <= lim[:, 0] + 1e-9) | (q >= lim[:, 1] - 1e-9)) & fr_
            if stop.any():
                info['frames_on_joint_stop'] += 1
            for j, b in enumerate(CHAIN):
                nm = b + '.' + S
                info['max_joint_change_per_joint_deg'][nm] = round(max(info['max_joint_change_per_joint_deg'].get(nm, 0.0), float(ch[j])), 3)
                if stop[j]:
                    info['joints_on_stop'][nm] = info['joints_on_stop'].get(nm, 0) + 1
                st[INFO['joints'][nm]['rig_state_key']] = float(q[j])
            _derived(st)
    info['mean_joint_change_deg'] = float(np.mean(allch))
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in info.items()}


# ------------------------------------------------------------------------------ the build's pass 2: sway, lines
RI = {n_: R.REST[n_].inverted() for n_ in R.ORDER}


def _sway(W0, loop):
    def resp(bone_name, lp, omega, zeta, gain=1.0):
        pos = [w[bone_name] @ lp for w in W0]
        if len(pos) < 4:
            return [Vector((0, 0, 0))] * len(pos)
        return bl_lines.sway_response(bl_lines.accel(pos, DT, loop), DT, omega, zeta, loop, gain)
    lsw = {}
    for name, d in R.LINES.items():
        if d['sway'] > 0:
            mid = (d['la'] + (RI[d['a'][0]] @ d['b'][1])) * 0.5
            lsw[name] = resp(d['a'][0], mid, SWAY_OMEGA[0] + SWAY_OMEGA[1] * (sum(map(ord, name)) % 5), 0.22, d['sway'])
    return resp, lsw


# how far each line swings in the build's own walk: the baked swing is held softly to that (as build_snowwalker.py
# holds its violent actions to its calm ones)
_wa = DESC['action']
_loop = {a[0]: a[3] for a in (NS['A'].ACTIONS if 'A' in NS and hasattr(NS['A'], 'ACTIONS') else R.ACTIONS)}.get(_wa, True)
SWAY_CAP = {k: max(0.004, max(v.length for v in vs)) for k, vs in _sway(W1[_wa], _loop)[1].items()}
del W1; NS.pop('W1', None); NS.pop('ALLW', None); NS.pop('WL', None)


def solve_action(sts, W0):
    resp, lsw = _sway(W0, False)
    for name, vs in lsw.items():
        cap = SWAY_CAP[name]
        lsw[name] = [v * (cap / math.hypot(cap, v.length)) for v in vs]
    ex = {}
    if ROBOT == 'gunwalker':
        ex['aer'] = resp('turret', RI['turret'] @ R.AERIAL_BASE, 9.0, 0.12)
        ex['sk'] = [resp('turret', RI['turret'] @ R.REST['skirt_%d' % (i + 1)].to_translation(), 7.0 + i, 0.2) for i in range(3)]
    if ROBOT == 'twincab':
        ex['shk'] = {}
        for S in SIDES:
            for k in (1, 2):
                b = 'shackle_%d.%s' % (k, S)
                ex['shk'][b] = resp('pod.' + S, RI['pod.' + S] @ R.REST[b].to_translation(), 6.0 + k, 0.10, 1.6)
    if ROBOT == 'pipebot':
        ex['ant'] = resp('antenna', Vector((0, 0, 0.55)), 11.0, 0.10)
        ex['shk'] = resp('tool_swivel', Vector((0, 0, -0.27)), 4.2, 0.08)
    Ws = []
    for i, st in enumerate(sts):
        w0 = W0[i]
        if ROBOT == 'gunwalker':
            Rt = w0['turret'].to_3x3().inverted()
            a = R.REST['aerial_1'].to_3x3().inverted() @ (R.REST['turret'].to_3x3() @ (Rt @ ex['aer'][i]))
            st['aerial'] = (max(-0.25, min(0.25, a.z * 0.55)), max(-0.25, min(0.25, -a.y * 0.55)))
            for k in range(3):
                v = Rt @ ex['sk'][k][i]
                st['skirt_%d' % (k + 1)] = max(radians(-4), min(radians(16), -v.y / 0.30))
        if ROBOT == 'twincab':
            for b, sw in ex['shk'].items():
                v = w0[R.PARENT[b]].to_3x3().inverted() @ sw[i]
                st[b] = max(radians(-35), min(radians(35), -v.x / 0.16))
        if ROBOT == 'pipebot':
            a = w0['antenna'].to_3x3().inverted() @ ex['ant'][i]
            st['antenna_tip'] = (max(-0.3, min(0.3, -a.y * 1.2)), max(-0.3, min(0.3, a.x * 1.2)))
            a = w0['tool_swivel'].to_3x3().inverted() @ ex['shk'][i]
            st['shackle'] = (max(-0.5, min(0.5, a.y / 0.35)), max(-0.5, min(0.5, -a.x / 0.35)))
        lines = {name: R.line_points(w0, d, lsw[name][i] if name in lsw else None) for name, d in R.LINES.items()}
        Ws.append(R.solve(st, lines=lines))
    return Ws


# ------------------------------------------------------------------------------ measures
def soles_from_states(sts):
    n = len(sts); ns = len(SIDES)
    c = np.zeros((n, ns, 3)); k = np.zeros((n, ns, 4, 3)); h = np.zeros((n, ns)); tilt = np.zeros((n, ns))
    for i, st in enumerate(sts):
        for s, S in enumerate(SIDES):
            Ms = sole_fk(st['_Pw'], S, leg_q(st, S))
            c[i, s] = Ms[:3, 3]; k[i, s] = corners_of(Ms, S)
            h[i, s] = atan2(Ms[1, 0], Ms[0, 0]); tilt[i, s] = math.acos(max(-1.0, min(1.0, Ms[2, 2])))
    return c, k, np.unwrap(h, axis=0), tilt


def soles_from_frames(Ws):
    n = len(Ws); ns = len(SIDES)
    c = np.zeros((n, ns, 3)); k = np.zeros((n, ns, 4, 3)); h = np.zeros((n, ns)); tilt = np.zeros((n, ns))
    for i, W in enumerate(Ws):
        for s, S in enumerate(SIDES):
            M = np.array(AW @ W[FOOT + '.' + S], dtype=float)
            c[i, s] = M[:3, 3] + M[:3, :3] @ SOLE_C[S]
            k[i, s] = (M[:3, :3] @ SOLE_K[S].T).T + M[:3, 3]
            h[i, s] = atan2(M[1, 0], M[0, 0]); tilt[i, s] = math.acos(max(-1.0, min(1.0, M[2, 2])))
    return c, k, np.unwrap(h, axis=0), tilt


def mapping_check(Ws, z, Q):
    n = len(Ws)
    hp = np.array([list((AW @ W[HULL]).to_translation()) for W in Ws])
    hr = [degrees(np.linalg.norm(rotvec(quat_R(Q[i, 3:7]).T @ np.array((AW @ W[HULL]).to_3x3(), dtype=float)))) for i, W in enumerate(Ws)]
    c, k, _h, _t = soles_from_frames(Ws)
    order = [str(x) for x in z['foot_names']]; ix = [order.index(S) for S in SIDES]
    eh = np.linalg.norm(hp - Q[:, :3], axis=1) * 1000
    ec = np.linalg.norm(c - np.array(z['feet'], dtype=float)[:n][:, ix], axis=2) * 1000
    ek = np.linalg.norm(k - np.array(z['corners'], dtype=float)[:n][:, ix], axis=3) * 1000
    return dict(hull_pos_mm=dict(max=round(float(eh.max()), 4), mean=round(float(eh.mean()), 4)), hull_rot_deg_max=round(float(max(hr)), 5),
                sole_centre_mm=dict(max=round(float(ec.max()), 4), mean=round(float(ec.mean()), 4)),
                sole_corner_mm=dict(max=round(float(ek.max()), 4), mean=round(float(ek.mean()), 4)))


def drift(sol, MK):
    c, k, h, tilt = sol
    slip, spin, exc, per = [], [], [], []
    hz, tl = [], []
    for s, S in enumerate(SIDES):
        m = MK[S]
        for a, b in runs_of(m['pin']):
            p = c[a:b + 1, s, :2]
            if b > a:
                slip += list(np.linalg.norm(np.diff(p, axis=0), axis=1)); spin += list(np.abs(np.diff(h[a:b + 1, s])))
            e_ = float(np.linalg.norm(p - p[0], axis=1).max())
            exc.append(e_); per.append(dict(foot=S, frames=[a + 1, b + 1], drift_mm=round(e_ * 1000, 3), heading_change_deg=round(float(degrees(np.abs(h[a:b + 1, s] - h[a, s]).max())), 3)))
        hz += list(np.abs(c[m['flat'], s, 2] - GROUND_Z)); tl += list(tilt[m['flat'], s])
    f = lambda v, sc=1000.0, fn=max: round(float(fn(v) * sc), 3) if len(v) else None
    return dict(planted_frames=int(sum(MK[S]['pin'].sum() for S in SIDES)), stances=len(exc),
                drift_per_stance_max_mm=f(exc), drift_per_stance_mean_mm=f(exc, 1000.0, np.mean),
                slip_max_mm_per_frame=f(slip), slip_mean_mm_per_s=f(slip, 1000.0 * R.FPS, np.mean),
                heading_change_per_stance_max_deg=round(max([p_['heading_change_deg'] for p_ in per]), 3) if per else None,
                spin_max_deg_per_frame=f(spin, degrees(1.0)),
                sole_centre_height_max_mm_while_flat=f(hz), sole_tilt_max_deg_while_flat=f(tl, degrees(1.0)),
                below_ground_max_mm=round(float(max(0.0, GROUND_Z - k[:, :, :, 2].min()) * 1000), 3), stance_list=per)


def joint_limits(sts):
    worst_, name, hits = 0.0, None, {}
    for n_, lim in JLIM.items():
        if n_.rsplit('.', 1)[0] in COUPLED:
            continue                                               # a slaved hinge has no stop of its own
        v = np.array([st[INFO['joints'][n_]['rig_state_key']] for st in sts])
        over = float(np.degrees(np.maximum(lim[0] - v, v - lim[1]).max()))
        if over > worst_:
            worst_, name = over, n_
        c = int(((v <= lim[0] + 1e-9) | (v >= lim[1] - 1e-9)).sum())
        if c:
            hits[n_] = c
    return dict(past_limit_max_deg=round(max(0.0, worst_), 3), past_limit_joint=name if worst_ > 0 else None, frames_at_or_past_limit=hits)


# ------------------------------------------------------------------------------ the clips
allm = {}
if os.path.exists(METRICS):
    try:
        allm = json.load(open(METRICS))
    except Exception as e:
        print('old metrics not read', e)
PB = ARM.pose.bones
SCN = bpy.context.scene
for CLIP in CLIPS:
    R.WARN.clear()
    z = np.load(os.path.join(RDIR, CLIP + '.npz'), allow_pickle=True)
    names = [str(x) for x in z['joint_names']]
    assert names == list(INFO['actuators']), 'joint order of the rollout differs from the model info'
    fps = int(z['fps']) if 'fps' in z else R.FPS
    QP = np.array(z['qpos'], dtype=float)
    n = len(QP)
    sts = [make_state(QP[i], names, i) for i in range(n)]
    q_rec = {S: np.array([leg_q(st, S) for st in sts]) for S in SIDES}
    MK = masks(z, sts)
    RES = dict(robot=ROBOT, clip=CLIP, rollouts=RDIR, frames=n, seconds=round(n * DT, 2), fps_rollout=fps, blend=bpy.data.filepath, scripts=SRC, lock=LOCK,
               z_mapping='simulator floor = world z = %.4f (the lowest sole of the rest pose is lifted to the simulator floor by ground_offset_z %.4f m)' % (GROUND_Z, float(INFO['ground_offset_z'])),
               heading_pinned=HAS_YAW,
               checks=dict(rest_worst_mm=round(worst[0] * 1000, 4), rest_worst_bone=worst[1], rest_frames_taken_from_blend=REST_FROM_BLEND, rig_bones_missing_in_blend=len(missing), blend_bones_not_in_rig=len(extra),
                           build_warnings=BUILD_WARN))
    W0 = [R.solve(st, lines=_rest_lines) for st in sts]
    mp = dict(note='rig (solve with the foot solver off, recorded hinge values) minus simulator, before the lock', against_recorded=mapping_check(W0, z, QP))
    if 'hf_hull' in z and 'hf_jpos' in z and 'hf_hz' in z:
        sub = int(round(float(z['hf_hz']) / fps))
        hh, hj = np.array(z['hf_hull'], dtype=float), np.array(z['hf_jpos'], dtype=float)
        if len(hh) >= n * sub and np.abs(hh[np.arange(n) * sub + sub - 1, :3] - QP[:, :3]).max() < 1e-5:
            Q1 = np.concatenate([hh[np.arange(n) * sub + sub - 2, :7], hj[np.arange(n) * sub + sub - 2]], axis=1)
            s1 = [make_state(Q1[i], names, i) for i in range(0, n, 4)]
            zz = {k_: np.array(z[k_])[0:n:4] for k_ in ('feet', 'corners')}; zz['foot_names'] = z['foot_names']
            mp['against_recorded_same_instant'] = mapping_check([R.solve(st, lines=_rest_lines) for st in s1], zz, Q1[0:n:4])
            mp['same_instant_note'] = 'feet and corners in the rollout are one physics step older than qpos; this row uses the hull and joints of that step (hf_hull, hf_jpos), every 4th frame'
    RES['mapping'] = mp
    log(CLIP, 'mapping, rig vs simulator:', json.dumps({k: v for k, v in mp.items() if k.startswith('against')}))
    bad = mp.get('against_recorded_same_instant', mp['against_recorded'])
    if bad['sole_corner_mm']['max'] > 5.0 or bad['hull_pos_mm']['max'] > 1.0:
        log('RIG DOES NOT MATCH THE SIMULATOR, stopping:', bad)
        RES['stopped'] = 'rig does not reproduce the simulator'
        allm[CLIP] = RES; json.dump(allm, open(METRICS, 'w'), indent=1)
        sys.exit(4)
    RES['planted_before_lock'] = drift(soles_from_frames(W0), MK)
    RES['joints_before_lock'] = joint_limits(sts)
    RES['contact'] = {S: dict(flat_frames=int(MK[S]['flat'].sum()), stance_frames=int(MK[S]['stance'].sum()), skid_frames=int(MK[S]['skid'].sum()), pinned_frames=int(MK[S]['pin'].sum())) for S in SIDES}
    log(CLIP, 'before lock:', {k: v for k, v in RES['planted_before_lock'].items() if k != 'stance_list'})
    if LOCK:
        RES['lock_pass'] = foot_lock(sts, MK, q_rec)
        log(CLIP, 'lock:', RES['lock_pass'])
        RES['planted_after_lock'] = drift(soles_from_states(sts), MK)
        RES['joints_after_lock'] = joint_limits(sts)
        log(CLIP, 'after lock:', {k: v for k, v in RES['planted_after_lock'].items() if k != 'stance_list'})
        log(CLIP, 'joint limits after lock:', RES['joints_after_lock'])
        W0 = [R.solve(st, lines=_rest_lines) for st in sts]
    R.WARN.clear()
    Ws = solve_action(sts, W0)
    fin = drift(soles_from_frames(Ws), MK)
    RES['final_solve'] = dict(drift_per_stance_max_mm=fin['drift_per_stance_max_mm'], slip_max_mm_per_frame=fin['slip_max_mm_per_frame'], below_ground_max_mm=fin['below_ground_max_mm'],
                              sole_centre_height_max_mm_while_flat=fin['sole_centre_height_max_mm_while_flat'], sole_tilt_max_deg_while_flat=fin['sole_tilt_max_deg_while_flat'],
                              cylinder_past_build_travel_mm={}, cylinder_travel_m={}, warnings=sorted(R.WARN))
    for name, d in R.CYL.items():
        Ls = [((W[d['b'][0]] @ d['lb']) - (W[d['a'][0]] @ d['la'])).length for W in Ws]
        RES['final_solve']['cylinder_travel_m'][name] = [round(min(Ls), 4), round(max(Ls), 4), round(d['dmin'], 4), round(d['dmax'], 4)]
        if d['dmin'] - min(Ls) > 1e-4 or max(Ls) - d['dmax'] > 1e-4:
            RES['final_solve']['cylinder_past_build_travel_mm'][name] = dict(shorter_than_sized=round(max(0.0, d['dmin'] - min(Ls)) * 1000, 1),
                                                                              longer_than_sized=round(max(0.0, max(Ls) - d['dmax']) * 1000, 1))
    # lines: longest end-to-end reach against the line's length
    short = {}
    for name, d in R.LINES.items():
        reach = max(((W[d['b'][0]] @ d['lb']) - (W[d['a'][0]] @ d['la'])).length for W in Ws)
        if reach > d['length']:
            short[name] = round((reach - d['length']) * 1000, 1)
    RES['final_solve']['lines_too_short_mm'] = short
    log(CLIP, 'final solve:', {k: v for k, v in RES['final_solve'].items() if k != 'cylinder_travel_m'})

    if KEY:
        aname = 'A_RL_' + '_'.join(x.capitalize() for x in CLIP.split('_'))
        if aname in bpy.data.actions:
            bpy.data.actions.remove(bpy.data.actions[aname])
        act = bpy.data.actions.new(aname)
        act.use_fake_user = True
        if ARM.animation_data is None:
            ARM.animation_data_create()
        ARM.animation_data.action = act
        bones = [b for b in R.ORDER if b != 'root' and b in PB]
        BAS = {b: [R.LOC[b].inverted() @ (W[R.PARENT[b]].inverted() @ W[b]) for W in Ws] for b in bones}
        LOCB = {HULL} | {b for b in bones if b.startswith('ln_') or max(m_.to_translation().length for m_ in BAS[b]) > 1e-6}
        prev = {}
        for i in range(n):
            f = i + 1
            for b in bones:
                basis = BAS[b][i]
                qn = basis.to_quaternion()
                if b in prev and prev[b].dot(qn) < 0:
                    qn.negate()
                prev[b] = qn
                pb = PB[b]
                pb.rotation_quaternion = qn
                pb.keyframe_insert('rotation_quaternion', frame=f)
                if b in LOCB:
                    pb.location = basis.to_translation()
                    pb.keyframe_insert('location', frame=f)
        try:
            ARM.animation_data.action_slot = act.slots[0]
        except Exception as e:
            print('slot', e)
        SCN.render.fps = R.FPS
        SCN.frame_start, SCN.frame_end = 1, n
        dev = 0.0
        for f in sorted({1, n // 3, n // 2, n}):
            SCN.frame_set(f)
            bpy.context.view_layer.update()
            for b in [HULL] + [b_ for S in SIDES for b_, _l, _j in RCHAIN[S]]:
                dev = max(dev, ((ARM.matrix_world @ PB[b].matrix).to_translation() - (AW @ Ws[f - 1][b]).to_translation()).length)
        SCN.frame_set(1)
        RES['action'] = aname
        RES['location_keyed_bones'] = len(LOCB)
        RES['checks']['blender_vs_maths_leg_bones_mm'] = round(dev * 1000, 4)
        log('keyed', aname, n, 'frames; evaluated leg bones within %.4f mm of the maths' % (dev * 1000))
    allm[CLIP if LOCK else CLIP + ' (no lock)'] = RES
    json.dump(allm, open(METRICS, 'w'), indent=1)
    del Ws, W0

log('metrics', METRICS)
if KEY:
    a0 = bpy.data.actions.get('A_RL_Forward')
    if a0:
        ARM.animation_data.action = a0
        try:
            ARM.animation_data.action_slot = a0.slots[0]
        except Exception as e:
            print('slot', e)
        SCN.frame_start, SCN.frame_end = 1, int(a0.frame_range[1])
    miss = [im.filepath for im in bpy.data.images if im.source == 'FILE' and not im.packed_file and not os.path.exists(bpy.path.abspath(im.filepath))]
    if miss:
        log('WARNING: image files not found from this .blend:', miss)
    bpy.ops.wm.save_mainfile()
    log('saved', bpy.data.filepath)
