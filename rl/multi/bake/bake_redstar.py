"""Bake one recorded simulator rollout of Red Star onto a COPY of its .blend, with planted soles pinned. Run in Blender:

    blender -b multi/bake/redstar_rl.blend --python multi/bake/bake_redstar.py -- <rollouts dir> <clip name> [--no-lock]
            [--no-key] [--readme-z] [--metrics out.json] [--model-info redstar_model_info.json] [--src <robot source dir>]

<rollouts dir>/<clip name>.npz: qpos (T, 7 + 12: hull xyz, quaternion w x y z, hinges in joint_names order), joint_names,
foot_names, ndown (T, 2), contact_sim (T, 2), feet (T, 2, 3), corners (T, 2, 4, 3); optional hf_hull / hf_jpos.
Writes the action A_RL_<Clip> into the open .blend (saved in place) and adds the clip's numbers to bake_metrics.json
beside this script.

Mapping (export/README.md, "Baking simulator motion back onto a rig"): the simulator's hull is the rig's pelvis; its
position and Z-Y-X angles go into the rig state (px, py, pz, yaw, pitch, roll), the twelve hinge values go in by name,
the rig's foot solver is switched off and rs_rig.solve does the rest (cylinders, hoses, cables), keyed bone by bone as
build_redstar.py keys its own actions. One difference from the README: pz = p.z - REST.z, WITHOUT subtracting
ground_offset_z. The simulator's floor is then the rig's ground (z = 0), where the build's own actions put the soles;
with the README's formula the whole machine sits ground_offset_z (0.12 m) lower. --readme-z applies the README's formula.

Foot lock (on unless --no-lock): a sole is planted while all four of its corners are down (ndown == 4) or it carries
more than 2 % of the weight (contact_sim). For each planted stretch the sole centre is pinned at one point (the mean of
where the simulator had it, moved if the leg cannot reach it on every frame) and one heading; its height and tilt stay
as simulated (the sole rolls on and off the ground), lifted on any frame until no corner is below the ground. In the
air the pin offset fades out after lift-off and in before touchdown over BLEND_FRAMES frames. The leg's
six joints are solved to that sole pose from the simulator's angles by a small numeric solver on the rig's own forward
kinematics, inside the joint limits (where the simulator itself holds a joint past its stop, no further than it went);
the hull keeps the simulator's motion. A loaded sole the simulator slides faster than SKID per frame is a skid: it is
not pinned.
"""
import bpy, sys, os, json, math, time
import numpy as np
from math import sin, cos, atan2, asin, radians, degrees, pi
from mathutils import Vector, Matrix

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))                    # rl-pilot
ARGS = sys.argv[sys.argv.index('--') + 1:]
opt = lambda k, d=None: ARGS[ARGS.index(k) + 1] if k in ARGS else d
_valued = ('--metrics', '--model-info', '--src')
_pos = [a for i, a in enumerate(ARGS) if not a.startswith('--') and (i == 0 or ARGS[i - 1] not in _valued)]
RDIR, CLIP = os.path.abspath(_pos[0]), _pos[1][:-4] if _pos[1].endswith('.npz') else _pos[1]
LOCK = '--no-lock' not in ARGS
KEY = '--no-key' not in ARGS
README_Z = '--readme-z' in ARGS
SRC = os.path.abspath(opt('--src', os.path.join(ROOT, 'export', 'src', 'redstar')))
INFO = json.load(open(opt('--model-info', os.path.join(ROOT, 'multi', 'model', 'redstar', 'redstar_model_info.json'))))
METRICS = os.path.abspath(opt('--metrics', os.path.join(HERE, 'bake_metrics.json')))
BLEND_FRAMES = 5                                   # frames over which a pin offset fades out / in
SKID = 0.012                                       # m per frame (0.29 m/s): a loaded sole the simulator slid faster than this is a skid
ROT_W = 0.5                                        # m per radian: weight of the sole's orientation error against its position error in the leg solver
ROW_W = np.array([1.0, 1.0, 0.15, 0.15, 0.15, 1.0])    # leg solver: x, y, z, rotation about x, y, z. Place and heading count most
T0 = time.time()
log = lambda *a: print('[bake %6.1fs]' % (time.time() - T0), *a, flush=True)

sys.path[:0] = [SRC, os.path.join(SRC, 'fidelity')]
import bl_lines
import rs_shape as SH
import rs_rig as R

# ------------------------------------------------------------------------------ pass 1, as build_redstar.py does it
ex, ey = SH.xy(0.0)
R.set_eye(ex)
_dm = SH.UPPER[R.DOOR_STAVES[1]]
R.set_door(max(SH.xy(_dm['th0'])[0], SH.xy(_dm['th1'])[0]) + _dm.get('proud', 0.0) + 0.046)
for _i in range(R.N_SKIRT):
    _a = 2 * pi * (_i + 0.5) / R.N_SKIRT
    _n = SH.normal(_a)
    R.set_skirt(_i, (*SH.xy(_a, R.SKIRT_Z, R.SKIRT_LIFT), R.SKIRT_Z), (-_n[1], _n[0], 0))
R.define_lines(lambda az, z: SH.xy(radians(az), z, 0.02))
R.finish_rest()
import rs_anim as AN
_ACTL = AN.actions()
FRAMES = {a: sts for a, sts, loop, gs in _ACTL}
LIMS = R.limit_states()
R.WARN.clear()
_savelen = {k: d['length'] for k, d in R.LINES.items()}
for d in R.LINES.values():
    d['length'] = 1e3
_rest_lines = {k: d['rest_pts'] for k, d in R.LINES.items()}
ALLW = [R.solve(st, lines=_rest_lines) for sts in FRAMES.values() for st in sts] + [R.solve(st, lines=_rest_lines) for st in LIMS]
for name, d in R.CYL.items():
    ds = [((w[d['b'][0]] @ d['lb']) - (w[d['a'][0]] @ d['la'])).length for w in ALLW]
    d.update(dmin=min(ds), dmax=max(ds))
for name, d in R.LINES.items():
    reach = max(((w[d['b'][0]] @ d['lb']) - (w[d['a'][0]] @ d['la'])).length for w in ALLW)
    d['reach'] = reach
    d['length'] = max(reach * 1.06, _savelen[name])
R.finish_rest()
R.WARN.clear()
_rest_lines = {k: d['rest_pts'] for k, d in R.LINES.items()}
del ALLW
log('rig maths ready:', len(R.ORDER), 'bones,', len(R.LINES), 'lines,', len(R.CYL), 'cylinders')

ARM = next(o for o in bpy.data.objects if o.type == 'ARMATURE')
AW = ARM.matrix_world.copy()
# the rig maths must describe the armature in this file: rest position of every bone
worst = max(((ARM.data.bones[b].head_local - R.REST[b].to_translation()).length, b) for b in R.ORDER if b in ARM.data.bones)
missing = [b for b in R.ORDER if b not in ARM.data.bones]
log('rest check: worst bone offset %.3f mm (%s), bones missing in the .blend %d' % (worst[0] * 1000, worst[1], len(missing)))
if (AW - Matrix.Identity(4)).to_3x3().to_scale().length > 1e-6 or AW.to_translation().length > 1e-6:
    log('WARNING: the armature object is not at the origin; keyed positions are in armature coordinates')

# ------------------------------------------------------------------------------ direct drive: the foot solver off
R._leg_ik = lambda st, P: None
DT = 1.0 / R.FPS
SIDES = [S for S, _ in R.SIDES]
CHAIN = ('hip_yaw', 'hip_ab', 'thigh', 'shin', 'foot', 'foot_roll')
HULL = 'pelvis'
REST_HULL = R.REST[HULL].to_translation()
DZ = float(INFO['ground_offset_z']) if README_Z else 0.0        # rig z = simulator z - DZ
JLIM = {n: np.radians(np.array(INFO['joints'][n]['range_deg'], dtype=float)) for n in INFO['joints']}
# sole centre and corners in the foot body's frame, from the model info (rest world coordinates) and the rig's rest frames
SOLE_C, SOLE_K = {}, {}
for S in SIDES:
    so = INFO['soles']['foot_roll.' + S]
    o = np.array(R.REST['foot_roll.' + S].to_translation())
    SOLE_C[S] = np.array([(so['x'][0] + so['x'][1]) / 2, (so['y'][0] + so['y'][1]) / 2, so['z']]) - o
    SOLE_K[S] = np.array([[so['x'][a], so['y'][b], so['z']] for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))]) - o      # order of the sole.S.0..3 sites


def quat_R(q):
    w, x, y, z = [float(v) for v in q]
    n = math.sqrt(w * w + x * x + y * y + z * z); w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def zyx(Rm):
    """yaw, pitch, roll with Rm = Rz(yaw) Ry(pitch) Rx(roll)."""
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
    if ang < 1e-10:
        return np.array([Rm[2, 1] - Rm[1, 2], Rm[0, 2] - Rm[2, 0], Rm[1, 0] - Rm[0, 1]]) / 2
    return np.array([Rm[2, 1] - Rm[1, 2], Rm[0, 2] - Rm[2, 0], Rm[1, 0] - Rm[0, 1]]) / (2 * sin(ang)) * ang


def hull_matrix(q):
    """Rig-world matrix of the pelvis for one qpos row (double precision)."""
    P = np.eye(4); P[:3, :3] = quat_R(q[3:7]); P[:3, 3] = [float(q[0]), float(q[1]), float(q[2]) - DZ]
    return P


def make_state(q, names, i):
    """Rig state for one qpos row: hull pose and the twelve hinges from the simulator, the rest from the stance pose."""
    st = R.pose_state()                                            # arms as in the stance every build action starts from; waist, eye, launchers at rest
    P = hull_matrix(q)
    st['px'], st['py'], st['pz'] = P[0, 3] - REST_HULL.x, P[1, 3] - REST_HULL.y, P[2, 3] - REST_HULL.z
    st['yaw'], st['pitch'], st['roll'] = zyx(P[:3, :3])
    for j, n in enumerate(names):
        st[INFO['joints'][n]['rig_state_key']] = float(q[7 + j])
    for S in SIDES:
        st['toe.' + S] = 0.0                                       # the simulator's foot is one rigid body
        st['wheel.' + S] = 0.0
        need = 0.55 * max(0.0, -st.get('elbow.' + S, 0.0) - radians(8))        # rs_anim.actions(): the forearm pushes the pauldron out
        st['pauldron.' + S] = min(radians(27), max(st.get('pauldron.' + S, 0.0), need))
    st['fan'] = 2 * pi * 6 * i / 56.0                              # the fan turns as in the build's walk
    st['_P'] = P
    return st


# ------------------------------------------------------------------------------ leg kinematics in double precision (the rig's LOC tables)
_LOCN = {b + '.' + S: np.array(R.LOC[b + '.' + S], dtype=float) for b in CHAIN for S in SIDES}
_AXIS = {b: R.JOINT[b + '.' + SIDES[0]][0] for b in CHAIN}
for b in CHAIN:
    for S in SIDES:
        assert R.JOINT[b + '.' + S][0] == _AXIS[b] and R.JOINT[b + '.' + S][2] == 'r' and R.PARENT[b + '.' + S] == (HULL if b == CHAIN[0] else CHAIN[CHAIN.index(b) - 1] + '.' + S)


def sole_fk(P, S, q6, jac=False):
    """Sole frame (4x4: origin at the sole centre, axes of the foot body) from the hull matrix and the leg's six angles;
    with jac also the 6 x 6 Jacobian (rows: position, then rotation times ROT_W)."""
    M = P
    ax, org = [], []
    for b, a in zip(CHAIN, q6):
        M = M @ _LOCN[b + '.' + S]
        ax.append(M[:3, 'XYZ'.index(_AXIS[b])].copy()); org.append(M[:3, 3].copy())
        M = M @ _rot(_AXIS[b], a)
    Ms = M.copy(); Ms[:3, 3] = M[:3, 3] + M[:3, :3] @ SOLE_C[S]
    if not jac:
        return Ms
    p = Ms[:3, 3]
    J = np.zeros((6, 6))
    for j in range(6):
        J[:3, j] = np.cross(ax[j], p - org[j]); J[3:, j] = ROT_W * ax[j]
    return Ms, J


def corners_of(Ms, S):
    return (Ms[:3, :3] @ (SOLE_K[S] - SOLE_C[S]).T).T + Ms[:3, 3]


def leg_ik(P, S, q_sim, Mt, iters=60):
    """Leg angles near the simulator's that put the sole on the pose Mt, inside the joint limits (a joint on its stop
    stays there while the step would push it further; the others take over). The simulator's own angles are the start
    and are never clipped: a joint it holds past its stop may come back but not go further. Where the stops leave no
    exact answer, the sole's place and heading are held ahead of its height and tilt (ROW_W). Returns q, position
    residual (m), orientation residual (rad), horizontal position residual (m)."""
    lim = np.array([JLIM[b + '.' + S] for b in CHAIN])
    q = np.array(q_sim, dtype=float)
    lo_, hi_ = np.minimum(lim[:, 0], q), np.maximum(lim[:, 1], q)    # where the simulator is past a stop, no further than it went

    def err(q_):
        Ms, J = sole_fk(P, S, q_, jac=True)
        return np.concatenate([Mt[:3, 3] - Ms[:3, 3], ROT_W * rotvec(Mt[:3, :3] @ Ms[:3, :3].T)]) * ROW_W, J * ROW_W[:, None]
    e, J = err(q)
    for _ in range(iters):
        if np.linalg.norm(e) < 1e-8:
            break
        free = np.ones(6, bool); step = np.zeros(6)
        for _inner in range(6):
            step = np.zeros(6)
            if not free.any():
                break
            step[free] = np.linalg.lstsq(J[:, free], e, rcond=1e-5)[0]
            out = free & (((q <= lo_ + 1e-12) & (step < 0)) | ((q >= hi_ - 1e-12) & (step > 0)))
            if not out.any():
                break
            free &= ~out
        big = np.abs(step).max()
        if big < 1e-11:
            break
        sc = min(1.0, 0.1 / big)
        for _half in range(6):                                       # shorter steps while the error does not fall
            q2 = np.clip(q + step * sc, lo_, hi_)
            e2, J2 = err(q2)
            if np.linalg.norm(e2) < np.linalg.norm(e) or sc < 0.02:
                break
            sc *= 0.5
        if np.linalg.norm(e2) >= np.linalg.norm(e):
            break
        q, e, J = q2, e2, J2
    e = e / ROW_W
    return q, float(np.linalg.norm(e[:3])), float(np.linalg.norm(e[3:]) / ROT_W), float(np.linalg.norm(e[:2]))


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
    """Per-frame offsets given on the frames of `pinned` (list of runs): fade them out after each run and in before the
    next over BLEND_FRAMES frames (one blend across a short gap). off: (n, k) array, changed in place."""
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


def sole_track(sts, S):
    """Sole frames of one leg over the clip, from the states' angles: list of 4x4, centres (n, 3), heading, pitch, roll."""
    Ms = [sole_fk(st['_P'], S, [st[b + '.' + S] for b in CHAIN]) for st in sts]
    e = np.array([zyx(M[:3, :3]) for M in Ms])
    return Ms, np.array([M[:3, 3] for M in Ms]), np.unwrap(e[:, 0]), e[:, 1], e[:, 2]


def masks(z, sts):
    """Per side: flat (all four corners down), stance (flat or loaded), skid (loaded but sliding), pinned (stance, no skid)."""
    n = len(sts); order = [str(x) for x in z['foot_names']]
    out = {}
    for S in SIDES:
        k = order.index(S)
        flat = close_gaps(np.array(z['ndown'])[:n, k] == 4)
        load = np.array(z['contact_sim'], dtype=bool)[:n, k] if 'contact_sim' in z else flat
        stance = close_gaps(flat | load)
        pos = sole_track(sts, S)[1]
        d_ = np.linalg.norm(np.diff(pos[:, :2], axis=0), axis=1)
        sp = np.zeros(n); sp[1:] = d_; sp[:-1] = np.maximum(sp[:-1], d_)
        skid = stance & (sp > SKID)
        pin = stance & ~skid
        for a, b in runs_of(pin):                                    # one pinned frame between skids is a skid too
            if b == a and ((a > 0 and skid[a - 1]) or (a < n - 1 and skid[a + 1])):
                pin[a] = False; skid[a] = True
        out[S] = dict(flat=flat & stance, stance=stance, skid=skid, pin=pin)
    return out


def foot_lock(sts, MK):
    """Pin planted soles. Changes the leg angles in sts. Returns numbers."""
    n = len(sts)
    info = dict(stances=0, pins_moved_for_reach=0, max_pin_offset_mm=0.0, max_heading_change_deg=0.0, max_joint_change_deg=0.0, max_joint_change_joint=None,
                max_joint_change_frame=None, mean_joint_change_deg=0.0, max_joint_change_per_joint_deg={},
                ik_residual_planted_max_mm=0.0, ik_residual_planted_horizontal_max_mm=0.0, ik_residual_air_horizontal_max_mm=0.0, ik_residual_planted_max_deg=0.0, ik_residual_air_max_mm=0.0, ik_residual_air_max_deg=0.0,
                raised_out_of_ground_max_mm=0.0, sim_past_limit_max_deg=0.0, frames_on_joint_stop=0, joints_on_stop={})
    allch = []
    for S in SIDES:
        qs = np.array([[st[b + '.' + S] for b in CHAIN] for st in sts])
        Ps = [st['_P'] for st in sts]
        Ms, pos, head, pit, rol = sole_track(sts, S)
        m = MK[S]
        prun = runs_of(m['pin'])
        info['stances'] += len(prun)

        def target(i, xy, h):
            """Sole pose: pinned place and heading; height and tilt as simulated, lifted until no corner is in the ground."""
            Mt = np.eye(4)
            Mt[:3, :3] = rz_ry_rx(h, pit[i], rol[i])
            Mt[:3, 3] = [xy[0], xy[1], pos[i, 2]]
            low = corners_of(Mt, S)[:, 2].min()
            if low < 0:
                Mt[2, 3] -= low
            return Mt, max(0.0, -low)
        off = np.zeros((n, 3))                                       # x, y, heading
        for a, b in prun:
            pin = np.array([pos[a:b + 1, 0].mean(), pos[a:b + 1, 1].mean()]); hp = float(head[a:b + 1].mean())
            best = None
            for _try in range(12):                                   # the leg must reach the pin on every planted frame
                worst_r, wv = 0.0, None
                for i in range(a, b + 1):
                    Mt, _ = target(i, pin, hp)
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
            off[a:b + 1, :2] = pin - pos[a:b + 1, :2]; off[a:b + 1, 2] = hp - head[a:b + 1]
        fade(prun, off, n)
        for i, st in enumerate(sts):
            Mt, up = target(i, pos[i, :2] + off[i, :2], head[i] + off[i, 2])
            q, res, rres, rxy = leg_ik(Ps[i], S, qs[i], Mt)
            planted = bool(m['stance'][i])
            for key, v in (('ik_residual_%s_max_mm' % ('planted' if planted else 'air'), res * 1000), ('ik_residual_%s_horizontal_max_mm' % ('planted' if planted else 'air'), rxy * 1000), ('ik_residual_%s_max_deg' % ('planted' if planted else 'air'), degrees(rres)),
                           ('raised_out_of_ground_max_mm', float(up) * 1000), ('max_pin_offset_mm', float(np.linalg.norm(Mt[:3, 3] - pos[i]) * 1000)),
                           ('max_heading_change_deg', abs(degrees(off[i, 2])))):
                info[key] = max(info[key], v)
            lim = np.array([JLIM[b + '.' + S] for b in CHAIN])
            info['sim_past_limit_max_deg'] = max(info['sim_past_limit_max_deg'], float(np.degrees(np.maximum(lim[:, 0] - qs[i], qs[i] - lim[:, 1]).max())))
            ch = np.degrees(np.abs(q - qs[i])); allch.append(ch)
            j = int(ch.argmax())
            if ch[j] > info['max_joint_change_deg']:
                info.update(max_joint_change_deg=float(ch[j]), max_joint_change_joint=CHAIN[j] + '.' + S, max_joint_change_frame=i + 1)
            stop = (q <= lim[:, 0] + 1e-9) | (q >= lim[:, 1] - 1e-9)
            if stop.any():
                info['frames_on_joint_stop'] += 1
            for j, b in enumerate(CHAIN):
                nm = b + '.' + S
                info['max_joint_change_per_joint_deg'][nm] = round(max(info['max_joint_change_per_joint_deg'].get(nm, 0.0), float(ch[j])), 3)
                if stop[j]:
                    info['joints_on_stop'][nm] = info['joints_on_stop'].get(nm, 0) + 1
                st[nm] = float(q[j])
    info['mean_joint_change_deg'] = float(np.mean(allch))
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in info.items()}


# ------------------------------------------------------------------------------ the build's pass 2: sway, lines
RI = {n_: R.REST[n_].inverted() for n_ in R.ORDER}


def skirt_lift(st, k):
    ak = 2 * pi * (k + 0.5) / R.N_SKIRT
    best = 0.0
    for S, s_ in R.SIDES:
        fwd = -st.get('thigh.' + S, 0.0)
        if fwd <= radians(10):
            continue
        yaw = st.get('hip_yaw.' + S, 0.0)
        px, py = 0.55 * cos(yaw), s_ * R.HIP_Y + 0.55 * sin(yaw)
        da = (atan2(py, px) - ak + pi) % (2 * pi) - pi
        w = max(0.0, cos(min(pi / 2, abs(da) * 0.9)))
        best = max(best, min(radians(17), (fwd - radians(10)) * 0.60) * w)
    return best


def solve_action(sts, W0):
    """Aerial, shackle, hung staves, hoses and cables from the acceleration of what they hang on, as build_redstar.py."""
    def resp(bone_name, lp, omega, zeta, gain=1.0):
        pos = [w[bone_name] @ lp for w in W0]
        if len(pos) < 4:
            return [Vector((0, 0, 0))] * len(pos)
        return bl_lines.sway_response(bl_lines.accel(pos, DT, False), DT, omega, zeta, False, gain)
    aer = resp('chest', RI['chest'] @ R.AERIAL, 9.0, 0.10)
    shk = resp('chest', RI['chest'] @ R.SHACKLE, 7.0, 0.15)
    sk = [resp('pelvis', RI['pelvis'] @ (R.REST['skirt_%d' % i].to_translation() - Vector((0, 0, 0.4))), 6.0 + 0.5 * i, 0.22) for i in range(R.N_SKIRT)]
    lsw = {}
    for name, d in R.LINES.items():
        if d['sway'] > 0:
            mid = (d['la'] + (RI[d['a'][0]] @ d['b'][1])) * 0.5
            lsw[name] = resp(d['a'][0], mid, 5.5 + 0.7 * (sum(map(ord, name)) % 5), 0.22, d['sway'])
    Ws = []
    for i, st in enumerate(sts):
        w0 = W0[i]
        Rc = w0['chest'].to_3x3().inverted()
        a = Rc @ aer[i]
        st['aerial'] = (max(-0.22, min(0.22, a.y * 0.5)), max(-0.22, min(0.22, -a.x * 0.5)))
        v = Rc @ shk[i]
        st['shackle'] = max(radians(-40), min(radians(40), v.y / 0.10 * 0.6))
        for k in range(R.N_SKIRT):
            fr = w0['skirt_%d' % k].to_3x3()
            out = (fr.inverted() @ sk[k][i]).y
            st['skirt_%d' % k] = max(radians(-3), min(0.0, out / 0.9)) - skirt_lift(st, k)
        lines = {name: R.line_points(w0, d, lsw[name][i] if name in lsw else None) for name, d in R.LINES.items()}
        Ws.append(R.solve(st, lines=lines))
    return Ws


# ------------------------------------------------------------------------------ measures
def rig_soles(Ws):
    """Sole centres (n, 2, 3) and corners (n, 2, 4, 3) from solved rig frames (armature object included), and headings / tilt."""
    n = len(Ws)
    c = np.zeros((n, 2, 3)); k = np.zeros((n, 2, 4, 3)); h = np.zeros((n, 2)); tilt = np.zeros((n, 2))
    for i, W in enumerate(Ws):
        for s, S in enumerate(SIDES):
            M = np.array(AW @ W['foot_roll.' + S], dtype=float)
            c[i, s] = M[:3, 3] + M[:3, :3] @ SOLE_C[S]
            k[i, s] = (M[:3, :3] @ SOLE_K[S].T).T + M[:3, 3]
            h[i, s] = atan2(M[1, 0], M[0, 0]); tilt[i, s] = math.acos(max(-1.0, min(1.0, M[2, 2])))
    return c, k, np.unwrap(h, axis=0), tilt


def mapping_check(Ws, z, tag_states):
    """Rig against the simulator's own record: hull position and orientation, sole centres, sole corners."""
    n = len(Ws)
    q = np.array(tag_states, dtype=float)
    hp = np.array([list((AW @ W[HULL]).to_translation()) for W in Ws]) + [0, 0, DZ]
    hr = [degrees(np.linalg.norm(rotvec(quat_R(q[i, 3:7]).T @ np.array((AW @ W[HULL]).to_3x3(), dtype=float)))) for i, W in enumerate(Ws)]
    c, k, _h, _t = rig_soles(Ws)
    c[:, :, 2] += DZ; k[:, :, :, 2] += DZ
    order = [str(x) for x in z['foot_names']]; ix = [order.index(S) for S in SIDES]
    eh = np.linalg.norm(hp - q[:, :3], axis=1) * 1000
    ec = np.linalg.norm(c - np.array(z['feet'], dtype=float)[:n][:, ix], axis=2) * 1000
    ek = np.linalg.norm(k - np.array(z['corners'], dtype=float)[:n][:, ix], axis=3) * 1000
    return dict(hull_pos_mm=dict(max=round(float(eh.max()), 4), mean=round(float(eh.mean()), 4)), hull_rot_deg_max=round(float(max(hr)), 5),
                sole_centre_mm=dict(max=round(float(ec.max()), 4), mean=round(float(ec.mean()), 4)),
                sole_corner_mm=dict(max=round(float(ek.max()), 4), mean=round(float(ek.mean()), 4)))


def drift(Ws, MK):
    """Planted soles (the pinned frames): how far they move while they should stand still."""
    c, k, h, tilt = rig_soles(Ws)
    n = len(Ws)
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
        hz += list(np.abs(c[m['flat'], s, 2])); tl += list(tilt[m['flat'], s])
    f = lambda v, sc=1000.0, fn=max: round(float(fn(v) * sc), 3) if len(v) else None
    return dict(planted_frames=int(sum(MK[S]['pin'].sum() for S in SIDES)), stances=len(exc),
                drift_per_stance_max_mm=f(exc), drift_per_stance_mean_mm=f(exc, 1000.0, np.mean),
                slip_max_mm_per_frame=f(slip), slip_mean_mm_per_s=f(slip, 1000.0 * R.FPS, np.mean),
                heading_change_per_stance_max_deg=round(max([p_['heading_change_deg'] for p_ in per]), 3) if per else None,
                spin_max_deg_per_frame=f(spin, degrees(1.0)),
                sole_centre_height_max_mm_while_ndown4=f(hz), sole_tilt_max_deg_while_ndown4=f(tl, degrees(1.0)),
                below_ground_max_mm=round(float(max(0.0, -k[:, :, :, 2].min()) * 1000), 3), stance_list=per)


def joint_limits(sts):
    worst, name, hits = 0.0, None, {}
    for n_, lim in JLIM.items():
        v = np.array([st[n_] for st in sts])
        over = float(np.degrees(np.maximum(lim[0] - v, v - lim[1]).max()))
        if over > worst:
            worst, name = over, n_
        c = int(((v <= lim[0] + 1e-9) | (v >= lim[1] - 1e-9)).sum())
        if c:
            hits[n_] = c
    return dict(past_limit_max_deg=round(max(0.0, worst), 3), past_limit_joint=name if worst > 0 else None, frames_at_or_past_limit=hits)


# ------------------------------------------------------------------------------ the clip
z = np.load(os.path.join(RDIR, CLIP + '.npz'), allow_pickle=True)
names = [str(x) for x in z['joint_names']]
assert names == list(INFO['actuators']), 'joint order of the rollout differs from the model info'
fps = int(z['fps']) if 'fps' in z else R.FPS
if fps != R.FPS:
    log('WARNING: rollout at %d fps, rig at %d fps' % (fps, R.FPS))
QP = np.array(z['qpos'], dtype=float)
n = len(QP)
sts = [make_state(QP[i], names, i) for i in range(n)]
MK = masks(z, sts)
RES = dict(clip=CLIP, rollouts=RDIR, frames=n, seconds=round(n * DT, 2), blend=bpy.data.filepath, lock=LOCK,
           z_mapping='README (pz = p.z - ground_offset_z - REST.z): the rig is ground_offset_z below the simulator' if README_Z else 'pz = p.z - REST.z: simulator floor = rig ground z = 0',
           checks=dict(rest_worst_mm=round(worst[0] * 1000, 4), rest_worst_bone=worst[1], bones_missing=len(missing)))

W0 = [R.solve(st, lines=_rest_lines) for st in sts]                # direct drive, lines at rest: enough for the legs
mp = dict(note='rig (rs_rig.solve, foot solver off) minus simulator, before the lock',
          against_recorded=mapping_check(W0, z, QP))
if 'hf_hull' in z and 'hf_jpos' in z and 'hf_hz' in z:
    # the recorded feet / corners are site positions MuJoCo computed at the start of the last physics step of each
    # frame, the recorded qpos is the state after it: compare again with the state one physics step earlier
    sub = int(round(float(z['hf_hz']) / fps))
    hh, hj = np.array(z['hf_hull'], dtype=float), np.array(z['hf_jpos'], dtype=float)
    if len(hh) >= n * sub and np.abs(hh[np.arange(n) * sub + sub - 1, :3] - QP[:, :3]).max() < 1e-5:
        Q1 = np.concatenate([hh[np.arange(n) * sub + sub - 2, :7], hj[np.arange(n) * sub + sub - 2]], axis=1)
        s1 = [make_state(Q1[i], names, i) for i in range(n)]
        mp['against_recorded_same_instant'] = mapping_check([R.solve(st, lines=_rest_lines) for st in s1], z, Q1)
        mp['same_instant_note'] = 'feet and corners in the rollout are one physics step (1/%d s) older than qpos; this row uses the hull and joints of that step (hf_hull, hf_jpos)' % int(round(float(z['hf_hz'])))
RES['mapping'] = mp
log('mapping, rig vs simulator:', json.dumps({k: v for k, v in mp.items() if k.startswith('against')}))
RES['planted_before_lock'] = drift(W0, MK)
RES['joints_before_lock'] = joint_limits(sts)
RES['contact'] = {S: dict(flat_frames=int(MK[S]['flat'].sum()), stance_frames=int(MK[S]['stance'].sum()), skid_frames=int(MK[S]['skid'].sum()), pinned_frames=int(MK[S]['pin'].sum())) for S in SIDES}
log('before lock:', {k: v for k, v in RES['planted_before_lock'].items() if k != 'stance_list'})
if LOCK:
    RES['lock_pass'] = foot_lock(sts, MK)
    log('lock:', RES['lock_pass'])
    W0 = [R.solve(st, lines=_rest_lines) for st in sts]
    RES['planted_after_lock'] = drift(W0, MK)
    RES['joints_after_lock'] = joint_limits(sts)
    log('after lock:', {k: v for k, v in RES['planted_after_lock'].items() if k != 'stance_list'})
    log('joint limits after lock:', RES['joints_after_lock'])
Ws = solve_action(sts, W0)
fin = drift(Ws, MK)
RES['final_solve'] = dict(drift_per_stance_max_mm=fin['drift_per_stance_max_mm'], slip_max_mm_per_frame=fin['slip_max_mm_per_frame'], below_ground_max_mm=fin['below_ground_max_mm'],
                          cylinder_past_build_travel_mm={}, warnings=sorted(R.WARN))
for name, d in R.CYL.items():
    Ls = [((W[d['b'][0]] @ d['lb']) - (W[d['a'][0]] @ d['la'])).length for W in Ws]
    if d['dmin'] - min(Ls) > 1e-4 or max(Ls) - d['dmax'] > 1e-4:   # the build sizes barrel and rod for dmin..dmax of its own actions
        RES['final_solve']['cylinder_past_build_travel_mm'][name] = dict(shorter_than_sized=round(max(0.0, d['dmin'] - min(Ls)) * 1000, 1),
                                                                          longer_than_sized=round(max(0.0, max(Ls) - d['dmax']) * 1000, 1))
log('final solve:', RES['final_solve'])

if KEY:
    aname = 'A_RL_' + '_'.join(x.capitalize() for x in CLIP.split('_'))
    if aname in bpy.data.actions:
        bpy.data.actions.remove(bpy.data.actions[aname])
    act = bpy.data.actions.new(aname)
    act.use_fake_user = True
    if ARM.animation_data is None:
        ARM.animation_data_create()
    ARM.animation_data.action = act
    PB = ARM.pose.bones
    LOCB = {'pelvis'} | {b for b in R.ORDER if b.startswith('ln_')} | {b for b in R.ORDER if R.JOINT.get(b) and R.JOINT[b][2] == 't'}
    prev = {}
    for i, W in enumerate(Ws):
        f = i + 1
        for b in R.ORDER:
            if b == 'root' or b not in PB:
                continue
            basis = R.LOC[b].inverted() @ (W[R.PARENT[b]].inverted() @ W[b])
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
    SCN = bpy.context.scene
    SCN.render.fps = R.FPS
    SCN.frame_start, SCN.frame_end = 1, n
    dev = 0.0
    for f in sorted({1, n // 3, n // 2, n}):                       # the evaluated armature against the maths
        SCN.frame_set(f)
        bpy.context.view_layer.update()
        for b in [HULL] + [c_ + '.' + S for c_ in CHAIN for S in SIDES]:
            dev = max(dev, ((ARM.matrix_world @ PB[b].matrix).to_translation() - (AW @ Ws[f - 1][b]).to_translation()).length)
    SCN.frame_set(1)
    RES['action'] = aname
    RES['checks']['blender_vs_maths_leg_bones_mm'] = round(dev * 1000, 4)
    log('keyed', aname, n, 'frames; evaluated leg bones within %.4f mm of the maths' % (dev * 1000))

allm = {}
if os.path.exists(METRICS):
    try:
        allm = json.load(open(METRICS))
    except Exception as e:
        print('old metrics not read', e)
allm[CLIP if LOCK else CLIP + ' (no lock)'] = RES
json.dump(allm, open(METRICS, 'w'), indent=1)
log('metrics', METRICS)
if KEY:
    miss = [im.filepath for im in bpy.data.images if im.source == 'FILE' and not im.packed_file and not os.path.exists(bpy.path.abspath(im.filepath))]
    if miss:
        log('WARNING: image files not found from this .blend:', miss)
    bpy.ops.wm.save_mainfile()
    log('saved', bpy.data.filepath)
