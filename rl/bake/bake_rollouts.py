"""Bake recorded simulator rollouts onto a COPY of the robot's .blend, and measure them and the hand-made actions the
same way. Run inside Blender:

    blender -b bake/ringcrab_rl.blend --python bake/bake_rollouts.py -- <rollouts dir>[;<dir2>...] <out json> [--no-key]
            [--prefix Trot_] [--no-lock] [--no-hand]

Foot-lock pass (on unless --no-lock): a foot is planted while the simulator's contact solver puts more than 2 % of the
machine's weight on it (the rollout's contact_sim). For each planted stretch the pad is pinned at one point (the mean of
where the simulator had it, at the pad's rest height: on the ground, never in it) and its heading is held; in the air
the pin offset fades out after lift-off and in before touchdown over a few frames. The leg's four joints are then
solved to the pinned target from the simulator's own angles (smallest change, inside the joint limits); the hull keeps
the simulator's motion. Raw and locked versions are both measured; --prefix names the actions A_RL_<prefix><clip>.

The robot's own rig maths (src/rc_rig.py, read-only copy) does the work: the simulator's hull pose and 16 leg angles
replace the hand-made body path and leg IK; everything else (cylinders, hoses, cables, whips, pads) is solved by
rc_rig.solve exactly as in the build, and every bone is keyed as the build keys it.
"""
import bpy, sys, os, json, math, zlib, time
import numpy as np
from mathutils import Vector, Matrix, Quaternion
from math import sin, cos, atan2, radians, degrees

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'src')); sys.path.insert(0, os.path.join(ROOT, 'src', 'fidelity'))
import rc_rig as R
import rc_anim
import bl_lines
from bl_mesh import T, Rz, Ry, frame

ARGS = sys.argv[sys.argv.index('--') + 1:]
RDIRS, OUT = ARGS[0].split(';'), ARGS[1]
KEY = '--no-key' not in ARGS
LOCK = '--no-lock' not in ARGS
HAND = '--no-hand' not in ARGS
PREFIX = ARGS[ARGS.index('--prefix') + 1] if '--prefix' in ARGS else ''
BLEND_FRAMES = 5                                   # frames over which a pin offset fades out / in
SKID = 0.006                                       # m per frame (0.14 m/s): a loaded foot the simulator slid faster than this is a skid, shown as one
T0 = time.time()
log = lambda *a: print('[bake %6.1fs]' % (time.time() - T0), *a, flush=True)

# ------------------------------------------------------------------------------ pass 1, as build_ringcrab.py does it
FRAMES = {}
for aname, fn, n, loop in R.ACTIONS:
    FRAMES[aname] = rc_anim.bake(aname, fn, n, loop)
FRAMES['P_RC_Ref'] = [R.ref_state()]
LIMS = R.limit_states()
R.WARN.clear()
_savelen = {k: d['length'] for k, d in R.LINES.items()}
for d in R.LINES.values():
    d['length'] = 1e3
_rest_lines = lambda: {k: d['rest_pts'] for k, d in R.LINES.items()}
W1 = {a: [R.solve(st, lines=_rest_lines()) for st in sts] for a, sts in FRAMES.items()}
WL = [R.solve(st, lines=_rest_lines()) for st in LIMS]
ALLW = [w for ws in W1.values() for w in ws] + WL
for name, d in R.CYL.items():
    ds = [((w[d['b'][0]] @ d['lb']) - (w[d['a'][0]] @ d['la'])).length for w in ALLW]
    dmin, dmax = min(ds), max(ds)
    Lc = dmin - 0.05
    Lr = dmax - Lc + 0.07
    d.update(dmin=dmin, dmax=dmax, Lc=Lc, Lr=Lr, ok=(Lr <= dmin - 0.02 and Lc > 0.08))
for name, d in R.LINES.items():
    reach = max(((w[d['b'][0]] @ d['lb']) - (w[d['a'][0]] @ d['la'])).length for w in ALLW)
    d['reach'] = reach
    d['length'] = max(reach * 1.08, _savelen[name])
R._finish_rest()
R.WARN.clear()
log('rig maths ready:', len(R.ORDER), 'bones')

ARM = next(o for o in bpy.data.objects if o.type == 'ARMATURE')
# the rig maths must describe the armature in this file: compare rest positions of every bone
worst = max(((ARM.data.bones[b].head_local - R.REST[b].to_translation()).length, b) for b in R.ORDER if b in ARM.data.bones)
missing = [b for b in R.ORDER if b not in ARM.data.bones]
log('rest check: worst bone offset %.2f mm (%s), missing %d' % (worst[0] * 1000, worst[1], len(missing)))

# ------------------------------------------------------------------------------ direct drive: hull pose and leg angles given
_ik, _bm = R._leg_ik, R.body_matrix
R._leg_ik = lambda st, P: None if '_P' in st else _ik(st, P)
R.body_matrix = lambda st: st['_P'] if '_P' in st else _bm(st)
DT = 1.0 / R.FPS


def rl_states(z):
    names = [str(n) for n in z['joint_names']]
    out = []
    for i, q in enumerate(z['qpos']):
        st = R.base_state()
        st['_P'] = T(float(q[0]), float(q[1]), float(q[2])) @ Quaternion((float(q[3]), float(q[4]), float(q[5]), float(q[6]))).to_matrix().to_4x4()
        for j, n in enumerate(names):
            st[n] = float(q[7 + j])
        st['fan'] = 2 * math.pi * 8 * i / 120.0                 # the fan turns as in the hand-made walk
        out.append(st)
    return out


def solve_action(sts, loop):
    """Pass 2 of the build: whips and hoses swing from their mounts' acceleration, lines are solved to their length."""
    n = len(sts)
    W0 = [R.solve(st, lines=_rest_lines()) for st in sts]

    def resp(bone_name, lp, omega, zeta, gain=1.0):
        if n < 3:
            return [Vector((0, 0, 0))] * n
        pos = [w[bone_name] @ lp for w in W0]
        return bl_lines.sway_response(bl_lines.accel(pos, DT, loop), DT, omega, zeta, loop, gain)
    wsw = {}
    for name, d in R.WHIPS.items():
        lp = R.REST[d['parent']].inverted() @ d['base']
        if d['kind'] == 'hang':
            L = d['seg'] * d['n']
            wsw[name] = [v / max(L, 0.2) * 1.6 for v in resp(d['parent'], lp, math.sqrt(9.81 / max(L * 0.7, 0.1)), 0.10)]
        else:
            wsw[name] = resp(d['parent'], lp, 10.0 + (zlib.crc32(name.encode()) % 4), 0.10, 1.0)
    lsw = {}
    for name, d in R.LINES.items():
        if d['sway'] > 0:
            mid = (d['la'] + (R.REST[d['a'][0]].inverted() @ d['b'][1])) * 0.5
            lsw[name] = resp(d['a'][0], mid, 5.5 + 0.7 * (zlib.crc32(name.encode()) % 5), 0.22, d['sway'])
    Ws = []
    for i, st in enumerate(sts):
        st['sway'] = {k: v[i] for k, v in wsw.items()}
        w0 = R.solve(st, lines=_rest_lines())
        lines = {name: R.line_points(w0, d, lsw[name][i] if name in lsw else None) for name, d in R.LINES.items()}
        Ws.append(R.solve(st, lines=lines))
    return Ws


# ------------------------------------------------------------------------------ one measure for both versions
QS = [Q for Q, f, s in R.LEGS]
TOL = 0.012                                      # m above the pad's rest height that still counts as planted


# ------------------------------------------------------------------------------ foot lock
_solve = R.solve


def _solve_pads(st, lines=None):
    """rc_rig.solve, then the pad headings of the lock pass (pads stay flat; a planted pad does not spin)."""
    W = _solve(st, lines)
    for Q, h in st.get('_padyaw', {}).items():
        W['pad.' + Q] = frame(W['pad.' + Q].to_translation(), x=Vector((cos(h), sin(h), 0.0)), z=(0, 0, 1))
    return W


R.solve = _solve_pads
LEGJ = ('hip_yaw', 'thigh', 'shin', 'lower')
JLIM = np.radians(np.array([R.LIMITS[k] for k in LEGJ]))        # 4 x (lo, hi)


_LOCN = {b_: np.array(R.LOC[b_], dtype=float) for b_ in R.ORDER if b_.split('.')[0] in LEGJ + ('pad',)}


def _rot(axis, a):
    c, s_ = cos(a), sin(a); M = np.eye(4)
    if axis == 'Z':
        M[0, 0], M[0, 1], M[1, 0], M[1, 1] = c, -s_, s_, c
    else:
        M[0, 0], M[0, 2], M[2, 0], M[2, 2] = c, s_, -s_, c
    return M


def pad_pos(P, Q, q4, jac=False):
    """Pad pivot in the world from the hull matrix and the leg's four angles (double precision), the last link's
    matrix, and (jac) the 3 x 4 Jacobian."""
    M = np.array(P, dtype=float) if not isinstance(P, np.ndarray) else P
    ax, org = [], []
    for k, axis, a in zip(LEGJ, 'ZYYY', q4):
        M = M @ _LOCN[k + '.' + Q]
        ax.append(M[:3, 2].copy() if axis == 'Z' else M[:3, 1].copy()); org.append(M[:3, 3].copy())
        M = M @ _rot(axis, a)
    p = (M @ _LOCN['pad.' + Q])[:3, 3]
    if not jac:
        return p, M
    return p, M, np.stack([np.cross(ax[j], p - org[j]) for j in range(4)], 1)


def leg_ik(P, Q, q_sim, target, iters=40):
    """Leg angles nearest the simulator's that put the pad on target, inside the joint limits (a joint on its stop
    stays there while the step would push it further; the other joints take over). Returns q, residual in metres."""
    lo_, hi_ = JLIM[:, 0], JLIM[:, 1]
    q = np.clip(np.array(q_sim, dtype=float), lo_, hi_)
    for _ in range(iters):
        p, _m, J = pad_pos(P, Q, q, jac=True)
        err = target - p
        if np.linalg.norm(err) < 1e-7:
            break
        free = np.ones(4, bool); step = np.zeros(4)
        for _inner in range(4):
            step = np.zeros(4)
            if not free.any():
                break
            step[free] = np.linalg.lstsq(J[:, free], err, rcond=1e-6)[0]
            out = free & (((q <= lo_ + 1e-12) & (step < 0)) | ((q >= hi_ - 1e-12) & (step > 0)))
            if not out.any():
                break
            free &= ~out
        big = np.abs(step).max()
        if big < 1e-10:
            break
        q = np.clip(q + step * min(1.0, 0.1 / big), lo_, hi_)
    return q, float(np.linalg.norm(target - pad_pos(P, Q, q)[0]))


def _smooth(u):
    u = min(1.0, max(0.0, u))
    return u * u * (3 - 2 * u)


def stance_runs(mask):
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


def sim_stance(z, n):
    """Planted feet per frame from the simulator's contact forces, as {Q: bool array}. One-frame gaps are closed."""
    order = [str(x) for x in z['foot_names']]
    cs = np.array(z['contact_sim'] if 'contact_sim' in z else z['contact'], dtype=bool)[:n]
    out = {}
    for Q in QS:
        m = cs[:, order.index(Q)].copy()
        for i in range(1, n - 1):
            if not m[i] and m[i - 1] and m[i + 1]:
                m[i] = True
        out[Q] = m
    return out


def split_skids(sts, contact):
    """contact {Q: bool} -> (planted {Q: bool}, skid {Q: bool}): a loaded foot that the simulator moved more than SKID
    per frame is skidding (a shove, a hard stop); it stays on the ground but is not pinned. A planted stretch of one
    frame between skids is a skid too."""
    n = len(sts); planted, skid = {}, {}
    for Q in QS:
        pos = np.array([pad_pos(np.array(st['_P'], dtype=float), Q, [st[k + '.' + Q] for k in LEGJ])[0] for st in sts])
        sp = np.zeros(n); d_ = np.linalg.norm(np.diff(pos[:, :2], axis=0), axis=1)
        sp[1:] = d_; sp[:-1] = np.maximum(sp[:-1], d_)
        c = np.array(contact[Q], dtype=bool)
        sk = c & (sp > SKID)
        pl = c & ~sk
        for a, b in stance_runs(pl):
            if b == a and ((a > 0 and sk[a - 1]) or (a < n - 1 and sk[a + 1])):
                pl[a] = False; sk[a] = True
        planted[Q], skid[Q] = pl, sk
    return planted, skid


def foot_lock(sts, stance, skid=None):
    """Pin planted pads. Changes the leg angles in sts (list of states) and sets st['_padyaw']. Returns numbers."""
    n = len(sts)
    info = dict(max_pin_offset_mm=0.0, max_joint_change_deg=0.0, ik_residual_planted_max_mm=0.0, ik_residual_air_max_mm=0.0, stances=0,
                pins_moved_for_reach=0, frames_on_joint_stop=0, raised_in_air_mm=0.0)
    Ps = [np.array(st['_P'], dtype=float) for st in sts]
    for Q in QS:
        qs = np.array([[st[k + '.' + Q] for k in LEGJ] for st in sts])
        raw = [pad_pos(Ps[i], Q, qs[i]) for i in range(n)]
        pos = np.array([r[0] for r in raw])
        head = np.unwrap([atan2(r[1][1, 0], r[1][0, 0]) for r in raw])
        runs = stance_runs(stance[Q])
        info['stances'] += len(runs)
        off = np.zeros((n, 3)); hoff = np.zeros(n)
        pins = []
        for a, b in runs:
            pin = np.array([pos[a:b + 1, 0].mean(), pos[a:b + 1, 1].mean(), R.PAD_H])
            for _try in range(12):                                   # the leg must reach the pin on every planted frame
                worst, wv = 0.0, None
                for i in range(a, b + 1):
                    q, res = leg_ik(Ps[i], Q, qs[i], pin)
                    if res > worst:
                        worst, wv = res, pad_pos(Ps[i], Q, q)[0] - pin
                if worst < 2e-5:
                    break
                pin[:2] += wv[:2] * 1.02; info['pins_moved_for_reach'] += 1 if _try == 0 else 0
            hp = float(head[a:b + 1].mean())
            pins.append((a, b, pin, hp))
            off[a:b + 1] = pin - pos[a:b + 1]; hoff[a:b + 1] = hp - head[a:b + 1]
        for k in range(len(pins) + 1):                               # the stretches in the air
            prev = pins[k - 1] if k > 0 else None
            nxt = pins[k] if k < len(pins) else None
            i0 = prev[1] + 1 if prev else 0
            i1 = nxt[0] - 1 if nxt else n - 1
            if i1 < i0:
                continue
            d_out = (prev[2] - pos[prev[1]], prev[3] - head[prev[1]]) if prev else None
            d_in = (nxt[2] - pos[nxt[0]], nxt[3] - head[nxt[0]]) if nxt else None
            L = i1 - i0 + 2                                          # frames from lift-off to touchdown
            for i in range(i0, i1 + 1):
                o = np.zeros(3); ho = 0.0
                if d_out is not None and d_in is not None and L < 2 * BLEND_FRAMES:
                    u = _smooth((i - prev[1]) / L)                   # short swing: one blend across it
                    o = (1 - u) * d_out[0] + u * d_in[0]; ho = (1 - u) * d_out[1] + u * d_in[1]
                else:
                    if d_out is not None:
                        w = 1.0 - _smooth((i - prev[1]) / BLEND_FRAMES); o = o + w * d_out[0]; ho += w * d_out[1]
                    if d_in is not None:
                        w = 1.0 - _smooth((nxt[0] - i) / BLEND_FRAMES); o = o + w * d_in[0]; ho += w * d_in[1]
                off[i] = o; hoff[i] = ho
        tgt = pos + off
        info['raised_in_air_mm'] = max(info['raised_in_air_mm'], float((R.PAD_H - tgt[:, 2]).max() * 1000))
        tgt[:, 2] = np.maximum(tgt[:, 2], R.PAD_H)                   # never in the ground
        if skid is not None:
            tgt[skid[Q], 2] = R.PAD_H                                # a skidding foot slides on the ground
        info['max_pin_offset_mm'] = max(info['max_pin_offset_mm'], float(np.linalg.norm(tgt - pos, axis=1).max() * 1000))
        for i, st in enumerate(sts):
            q, res = leg_ik(Ps[i], Q, qs[i], tgt[i])
            key = 'ik_residual_planted_max_mm' if stance[Q][i] else 'ik_residual_air_max_mm'
            info[key] = max(info[key], res * 1000)
            info['max_joint_change_deg'] = max(info['max_joint_change_deg'], float(np.degrees(np.abs(q - qs[i]).max())))
            if ((q <= JLIM[:, 0] + 1e-9) | (q >= JLIM[:, 1] - 1e-9)).any():
                info['frames_on_joint_stop'] += 1
            for j, k in enumerate(LEGJ):
                st[k + '.' + Q] = float(q[j])
            st.setdefault('_padyaw', {})[Q] = float(head[i] + hoff[i])
    return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in info.items()}


def measure(Ws, sts, root=None, stance=None):
    """root(i) -> world offset of the armature at frame i (the hand-made walk is keyed in place).
    stance: {Q: bool per frame} from the simulator's contact forces -> slip and sinking of those planted feet too."""
    n = len(Ws)
    off = [root(i) if root else Vector((0, 0, 0)) for i in range(n)]
    pads = np.array([[list(W['pad.' + Q].to_translation() + off[i]) for Q in QS] for i, W in enumerate(Ws)])        # n, 4, 3
    com = np.array([list(rc_anim.com(W) + off[i]) for i, W in enumerate(Ws)])
    hull = np.array([list(W['pelvis'].to_translation() + off[i]) for i, W in enumerate(Ws)])
    down = pads[:, :, 2] < R.PAD_H + TOL
    margins = np.array([rc_anim.support_margin((com[i, 0], com[i, 1]), [(pads[i, k, 0], pads[i, k, 1]) for k in range(4) if down[i, k]]) for i in range(n)])
    foot_up = down.sum(1) < 4
    # slip: horizontal travel of a pad between two frames on which it is planted
    d = np.linalg.norm(pads[1:, :, :2] - pads[:-1, :, :2], axis=2)
    both = down[1:] & down[:-1]
    slip = d[both]
    # the same, away from lift-off and touchdown: planted on the 3 frames before and after as well
    held = both.copy()
    for k in range(1, 4):
        held[k:] &= both[:-k]; held[:-k] &= both[k:]
        held[:k] = False; held[-k:] = False
    slip_h = d[held]
    # total distance each foot slides while held, per metre the machine travels is not defined for turning: report per second
    # steps: touchdowns per foot
    periods, strides = [], []
    for k in range(4):
        td = [i for i in range(1, n) if down[i, k] and not down[i - 1, k]]
        for a, b in zip(td, td[1:]):
            periods.append((b - a) * DT); strides.append(float(np.linalg.norm(pads[b, k, :2] - pads[a, k, :2])))
    lifts = pads[:, :, 2].max(0) - R.PAD_H
    limits = {}
    for key in ('hip_yaw', 'thigh', 'shin', 'lower'):
        vals = [math.degrees(st[key + '.' + Q]) for st in sts for Q in QS]
        lo, hi = R.LIMITS[key]
        limits[key] = [round(min(vals), 1), round(max(vals), 1), lo, hi]
    cyl_worst = 0.0; cyl_name = None
    for name, c in R.CYL.items():
        for W in Ws:
            L = ((W[c['b'][0]] @ c['lb']) - (W[c['a'][0]] @ c['la'])).length
            over = max(c['dmin'] - L, L - c['dmax'])
            if over > cyl_worst:
                cyl_worst, cyl_name = over, name + (' short' if L < c['dmin'] else ' long')
    line_tight = 0.0
    for name, c in R.LINES.items():
        for W in Ws:
            L = ((W[c['b'][0]] @ c['lb']) - (W[c['a'][0]] @ c['la'])).length
            line_tight = max(line_tight, L - c['length'])
    yaw = np.unwrap([math.atan2(W['pelvis'][1][0], W['pelvis'][0][0]) for W in Ws])
    ex = {}
    if stance is not None:
        st_ = np.array([stance[Q][:n] for Q in QS]).T                                  # n, 4
        bs = st_[1:] & st_[:-1]
        sl = d[bs]
        spin = np.abs(np.diff(np.unwrap(np.array([[math.atan2(W['pad.' + Q][1][0], W['pad.' + Q][0][0]) for Q in QS] for W in Ws]), axis=0), axis=0))[bs]
        zz = pads[:, :, 2][st_]
        over = max(max(max(lo - v, v - hi) for v in [math.degrees(st[key + '.' + Q]) for st in sts for Q in QS]) for key, (lo, hi) in ((k, R.LIMITS[k]) for k in ('hip_yaw', 'thigh', 'shin', 'lower')))
        ex = dict(planted_frames=int(st_.sum()), planted_slip_max_mm_per_frame=round(float(sl.max() * 1000), 3) if len(sl) else None,
                  planted_slip_mean_mm_per_s=round(float(sl.mean() * 1000 * R.FPS), 3) if len(sl) else None,
                  planted_spin_max_deg_per_frame=round(float(np.degrees(spin.max())), 3) if len(spin) else None,
                  planted_height_error_max_mm=round(float(np.abs(zz - R.PAD_H).max() * 1000), 3) if len(zz) else None,
                  below_ground_max_mm=round(float(max(0.0, R.PAD_H - pads[:, :, 2].min()) * 1000), 3),
                  joint_past_limit_max_deg=round(float(max(0.0, over)), 3))
    return dict(ex,
        frames=n, seconds=round(n * DT, 2),
        frames_foot_up=int(foot_up.sum()),
        frames_com_outside=int((margins < 0).sum()),
        frames_com_outside_foot_up=int(((margins < 0) & foot_up).sum()),
        min_margin_m=round(float(margins.min()), 3),
        slip_max_mm_per_frame=round(float(slip.max() * 1000), 2) if len(slip) else None,
        slip_mean_mm_per_s=round(float(slip.mean() * 1000 * R.FPS), 2) if len(slip) else None,
        slip_held_max_mm_per_frame=round(float(slip_h.max() * 1000), 2) if len(slip_h) else None,
        slip_held_mean_mm_per_s=round(float(slip_h.mean() * 1000 * R.FPS), 2) if len(slip_h) else None,
        sink_max_mm=round(float((R.PAD_H - pads[:, :, 2].min()) * 1000), 2),
        step_period_s=round(float(np.mean(periods)), 2) if periods else None,
        stride_m=round(float(np.mean(strides)), 3) if strides else None,
        steps=int(sum(1 for k in range(4) for i in range(1, n) if down[i, k] and not down[i - 1, k])),
        foot_lift_max_m=[round(float(x), 3) for x in lifts],
        hull_height_range_m=round(float(hull[:, 2].max() - hull[:, 2].min()), 3),
        hull_height_std_m=round(float(hull[:, 2].std()), 4),
        hull_height_mean_m=round(float(hull[:, 2].mean()), 3),
        travel_xy_m=[round(float(v), 3) for v in (hull[-1, :2] - hull[0, :2])],
        speed_m_s=round(float(np.linalg.norm(hull[-1, :2] - hull[0, :2]) / ((n - 1) * DT)), 3),
        yaw_deg=round(float(np.degrees(yaw[-1] - yaw[0])), 1),
        joint_range_deg=limits,
        cylinder_past_sized_travel_mm=round(cyl_worst * 1000, 1), cylinder_worst=cyl_name,
        line_pulled_tight_mm=round(line_tight * 1000, 1))


RES = dict(hand={}, rl={}, checks=dict(rest_worst_mm=round(worst[0] * 1000, 3), rest_worst_bone=worst[1], bones_missing=len(missing)))


def w2(aname):
    return solve_action(FRAMES[aname], next(l for a, _, _, l in R.ACTIONS if a == aname))


if os.path.exists(OUT):                                        # add to an earlier measure file
    try:
        old = json.load(open(OUT))
        for k in ('hand', 'rl', 'rl_raw', 'lock'):
            RES.setdefault(k, {}).update(old.get(k, {}))
    except Exception as e:
        print('old metrics not read', e)
for k in ('rl_raw', 'lock'):
    RES.setdefault(k, {})
for aname in (('A_RC_Walk', 'A_RC_StartStop', 'A_RC_Turn', 'A_RC_Hit') if HAND else ()):
    Ws = w2(aname); sts = FRAMES[aname]
    if aname == 'A_RC_Walk':                       # two cycles, moving at its own speed so planted feet stay put
        Ws, sts = Ws + Ws, sts + sts
        RES['hand'][aname] = measure(Ws, sts, root=lambda i: Vector((0, R.SPEED * i * DT, 0)))
    else:
        RES['hand'][aname] = measure(Ws, sts)
    log('hand', aname, {k: RES['hand'][aname][k] for k in ('frames', 'frames_com_outside', 'min_margin_m', 'slip_max_mm_per_frame', 'step_period_s', 'stride_m', 'hull_height_range_m')})

PB = ARM.pose.bones
LOCB = {'pelvis'} | {b for b in R.ORDER if b.startswith(('ln_', 'bank.', 'msl.'))}
for RDIR, f in [(d_, f_) for d_ in RDIRS for f_ in sorted(os.listdir(d_))]:
    if not f.endswith('.npz'):
        continue
    name = PREFIX + f[:-4]
    z = np.load(os.path.join(RDIR, f), allow_pickle=True)
    if len(z['qpos']) < 3:
        RES['rl'][name] = dict(frames=int(len(z['qpos'])), note='rollout too short (fell)'); continue
    sts = rl_states(z)
    contact = sim_stance(z, len(sts))
    stance, skid = split_skids(sts, contact)
    Ws = solve_action(sts, False)
    RES['rl_raw'][name] = measure(Ws, sts, stance=stance)
    R.WARN.clear()
    log('raw ', name, {k: RES['rl_raw'][name][k] for k in ('planted_slip_mean_mm_per_s', 'planted_slip_max_mm_per_frame', 'below_ground_max_mm', 'slip_held_mean_mm_per_s', 'sink_max_mm')})
    if LOCK:
        RES['lock'][name] = foot_lock(sts, stance, skid)
        RES['lock'][name].update(contact_frames=int(sum(c.sum() for c in contact.values())), skid_frames=int(sum(c.sum() for c in skid.values())),
                                 contact_source='simulator contact force > 2 % of weight' if 'contact_sim' in z else 'foot height (old rollout)')
        Ws = solve_action(sts, False)
        log('lock', name, RES['lock'][name])
    m = measure(Ws, sts, stance=stance)
    log('done', name, {k: m[k] for k in ('planted_slip_mean_mm_per_s', 'planted_slip_max_mm_per_frame', 'below_ground_max_mm', 'slip_held_mean_mm_per_s', 'sink_max_mm', 'joint_past_limit_max_deg', 'cylinder_past_sized_travel_mm')})
    # the rig's feet against the simulator's feet (same kinematics?)
    sim_feet = z['feet']; order = [str(x) for x in z['foot_names']]
    err = max((Ws[i]['pad.' + Q].to_translation() - Vector(sim_feet[i][order.index(Q)].tolist())).length for i in range(len(Ws)) for Q in QS)
    m['rig_vs_sim_foot_mm'] = round(err * 1000, 2)                 # after the lock this includes the pin offsets
    m['sim_frames_com_outside'] = int((z['margin'] < 0).sum())
    m['warnings'] = sorted(R.WARN); R.WARN.clear()
    RES['rl'][name] = m
    log('rl', name, {k: m[k] for k in ('frames', 'frames_com_outside', 'min_margin_m', 'slip_max_mm_per_frame', 'step_period_s', 'stride_m', 'hull_height_range_m', 'rig_vs_sim_foot_mm')})
    if not KEY:
        continue
    aname = 'A_RL_' + '_'.join(x.capitalize() for x in name.split('_'))
    if aname in bpy.data.actions:
        bpy.data.actions.remove(bpy.data.actions[aname])
    act = bpy.data.actions.new(aname)
    act.use_fake_user = True
    ARM.animation_data.action = act
    prev = {}
    for i, W in enumerate(Ws):
        fr = i + 1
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
            pb.keyframe_insert('rotation_quaternion', frame=fr)
            if b in LOCB:
                pb.location = basis.to_translation()
                pb.keyframe_insert('location', frame=fr)
    # evaluated armature against the maths, on a few frames
    try:
        ARM.animation_data.action_slot = act.slots[0]
    except Exception as e:
        print('slot', e)
    dev = 0.0
    for fr in (1, len(Ws) // 2, len(Ws)):
        bpy.context.scene.frame_set(fr)
        for Q in QS:
            p = ARM.matrix_world @ PB['pad.' + Q].matrix.to_translation()
            dev = max(dev, (p - Ws[fr - 1]['pad.' + Q].to_translation()).length)
    m['blender_vs_maths_pad_mm'] = round(dev * 1000, 3)
    m['action'] = aname
    log('keyed', aname, len(Ws), 'frames; evaluated pads within %.3f mm' % (dev * 1000))

json.dump(RES, open(OUT, 'w'), indent=1)
if KEY:
    bpy.ops.wm.save_mainfile()
    log('saved', bpy.data.filepath)
