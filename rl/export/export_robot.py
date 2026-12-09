"""General MuJoCo export for the script-built walkers. Plain Python + numpy + mujoco (no Blender).

    python export/export_robot.py <robot> [--no-config]

In:   export/robots/<robot>.json      the robot description (which bones are simulated, mass rule, references)
      export/dumps/<robot>_dump.json  written once by blender_dump.py from a copy of the robot's .blend and rig module
Out:  model/<robot>/<robot>.xml, model/<robot>/<robot>_model_info.json, configs/<robot>_earth.yaml

Conventions are the ring crab pilot's (rlpilot/env.py reads them from the model): body 1 = hull with a free joint,
every other joint a hinge with a position actuator in joint order, one site "foot.<leg>" per foot, keyframe "stand".
All body frames are world-aligned in the rest pose and sit on the rig bone's origin, joints are named after the rig
bones, so a simulator joint angle is the rig's own state value for that bone (radians).
"""
import json, os, sys, math
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
GRAV = 9.81
DT = 1.0 / 480.0
MARGIN = 3.0          # torque limit = MARGIN x static torque standing on all feet ...
SS_MARGIN = 1.5       # ... or SS_MARGIN x the torque that holds the rest pose on one foot (two-legged machines) ...
FLOOR_K = 1.5 * 0.6   # ... or FLOOR_K x (weight / legs) x lever to the sole (a sideways foot force of 0.6 x the leg's share),
                      # whichever is largest, but never more than the ground can feed into the joint through one sole
SAT_DEG = 3.0         # the position servo saturates at this many degrees of error
KD_RATIO = 0.12       # kv = KD_RATIO x kp
LUMP_RHO = 2000.0     # an unmodelled lump is given the inertia of a sphere of this density


# ================================================================================================ description + dump
def load(robot):
    desc = json.load(open(os.path.join(HERE, 'robots', robot + '.json')))
    dump = json.load(open(os.path.join(HERE, 'dumps', robot + '_dump.json')))
    return desc, dump


class Rig:
    def __init__(self, desc, dump):
        self.desc = desc
        self.bones = dump['rig']['bones']
        self.limits = dump['rig']['limits']
        self.signed = set(dump['rig'].get('signed', [])) | set(desc.get('mirror_right', []))
        self.sides = desc['sides']
        self.hull = desc['hull_bone']
        self.chain = {S: [b + '.' + S for b in desc['leg_chain']] for S in self.sides}
        self.sim = [self.hull] + [b for S in self.sides for b in self.chain[S]]
        self.coupled = desc.get('coupled', {})
        self.passive = set(desc.get('passive', []))
        self.rest = {n: np.array(b['rest']) for n, b in self.bones.items()}

    def parent(self, n):
        return self.bones[n]['parent'] if n in self.bones else None

    def body_of(self, bone):
        b = bone
        while b is not None:
            if b in self.sim:
                return b
            b = self.parent(b)
        return self.hull

    def sim_parent(self, n):
        return self.body_of(self.parent(n))

    def origin(self, n):
        return self.rest[n][:3, 3]

    def axis(self, n):
        ax = self.bones[n]['joint'][0]
        return self.rest[n][:3, :3] @ np.array({'X': (1, 0, 0), 'Y': (0, 1, 0), 'Z': (0, 0, 1)}[ax], float)

    def key(self, n):
        return self.bones[n]['joint'][1]

    def base(self, n):
        return n.rsplit('.', 1)[0]

    def side(self, n):
        return n.rsplit('.', 1)[1]

    def limit(self, n):
        """Degrees. PARTS.md / the rig's LIMITS; mirrored joints are flipped on the right side; a coupled joint takes
        its driver's range times the ratio."""
        b = self.base(n)
        ov = self.desc.get('limits_override', {})
        if b in self.coupled:
            drv, ratio = self.coupled[b]
            lo, hi = self.limit(drv + '.' + self.side(n))
            return tuple(sorted((lo * ratio, hi * ratio)))
        if n in ov:
            return tuple(ov[n])
        lo, hi = ov.get(b) or self.limits.get(n) or self.limits[b]
        if b in self.signed and self.side(n).endswith('R'):
            lo, hi = -hi, -lo
        return (lo, hi)


# ================================================================================================ mass
def apply_mass_rule(desc, dump, rig):
    """Per rig bone: mass, first moment and second-moment matrix about the world origin (rest pose), by the build's own
    rule as restated in the description."""
    mr = desc['mass']
    objs, pieces = dump['objects'], dump['pieces']
    src = os.path.join(HERE, desc['src'])
    mats_of = {}
    msrc = mr.get('materials', {})
    info_mats = {}
    if 'info' in msrc:
        info = json.load(open(os.path.join(src, msrc['info'])))
        info_mats = {p['name']: p.get('materials') or [] for p in info[msrc.get('list', 'part_list')] if isinstance(p, dict)}
    for on, o in objs.items():
        names = None
        if 'prop' in msrc and msrc['prop'] in o['props']:
            names = o['props'][msrc['prop']]
        if names is None and info_mats:
            k = on[len(msrc['strip']):] if msrc.get('strip') and on.startswith(msrc['strip']) else on
            names = info_mats.get(k)
        mats_of[on] = names if names else o['slots']
    acc = {}

    def add(bone, m, F, S):
        a = acc.setdefault(bone, [0.0, np.zeros(3), np.zeros((3, 3))])
        a[0] += m; a[1] += F; a[2] += S

    mode = mr.get('mode', 'per_material')
    vom = {}
    for p in pieces:
        vom[(p['ob'], p['mi'])] = vom.get((p['ob'], p['mi']), 0.0) + p['V']
    unknown = {}
    for p in pieces:
        o = objs[p['ob']]
        names = mats_of[p['ob']]
        mat = names[p['mi']] if p['mi'] < len(names) else (names[0] if names else '')
        mV, SV, mA, SA = np.array(p['mV']), np.array(p['SV']), np.array(p['mA']), np.array(p['SA'])
        if mode == 'per_material':
            rule = mr['rules'].get(mat)
            if rule is None:
                rule = mr['default']; unknown[mat] = unknown.get(mat, 0) + 1
            if rule['type'] == 'solid':
                sg = 1.0 if vom[(p['ob'], p['mi'])] >= 0 else -1.0
                k = sg * rule['rho']
                add(p['bone'], k * p['V'], k * mV, k * SV)
            else:
                k = rule['t'] * rule['rho'] * rule.get('k', 1.0)
                for pre, f in mr.get('thin', {}).items():
                    if p['ob'].startswith(pre):
                        k *= f; break
                add(p['bone'], k * p['A'], k * mA, k * SA)
        elif mode == 'wall':                 # per object: a hollow fabrication, or solid if it is thinner than its wall
            wall = max([mr['wall'].get(m, mr.get('wall_default', 0.01)) for m in names] or [mr.get('wall_default', 0.01)])
            V, Aob = abs(o['vol']), o['area']
            m_ob = mr['rho'] * (min(V, Aob * wall) if (o['closed'] and V > 0) else Aob * wall * 0.5)
            if len(names) == 1 and names[0] in mr.get('light', {}):
                m_ob *= mr['light'][names[0]] / mr['rho']
            k = m_ob / Aob
            add(p['bone'], k * p['A'], k * mA, k * SA)
        elif mode == 'fill_by_volume':       # per object: volume x density x a fill factor that depends on its size
            V, Aob = abs(o['vol']), o['area']
            rho = None
            for pre, r in mr.get('prefix_rho', {}).items():
                if p['ob'].startswith(pre):
                    rho = r
            if rho is None:
                rho = mr['rho'] * next(f for thr, f in mr['fill'] if V > thr)
            k = V * rho / Aob
            add(p['bone'], k * p['A'], k * mA, k * SA)
        else:
            raise SystemExit('unknown mass mode ' + mode)
    lumps = []
    for L in mr.get('lumps', []):
        m = float(L['kg'])
        if L['at'] == 'bone_centroid':
            a = acc[L['bone']]; c = a[1] / a[0]
        else:
            c = np.array(L['at'], float) + np.array(L.get('offset', [0, 0, 0]), float)
        r = (3 * m / (4 * math.pi * LUMP_RHO)) ** (1 / 3)
        lumps.append((L['bone'], m, c, r))
    for bone, m, c, r in lumps:
        add(bone, m, m * c, m * np.outer(c, c) + m * r * r / 5.0 * np.eye(3))
    return acc, unknown


def aggregate(acc, rig):
    groups = {}
    for bone, (m, F, S) in acc.items():      # signed: the pieces of a skinned hose only add up to its volume together
        g = groups.setdefault(rig.body_of(bone), dict(m=0.0, F=np.zeros(3), S=np.zeros((3, 3)), bones={}))
        g['m'] += m; g['F'] += F; g['S'] += S; g['bones'][bone] = m
    groups = {k: g for k, g in groups.items() if g['m'] > 1e-6}
    for name, g in groups.items():
        c = g['F'] / g['m']
        I0 = np.trace(g['S']) * np.eye(3) - g['S']
        I = I0 - g['m'] * (c.dot(c) * np.eye(3) - np.outer(c, c))
        I = 0.5 * (I + I.T)
        w, Vv = np.linalg.eigh(I)
        g['fixed'] = False
        # physical tensor: positive and obeying the triangle inequality; otherwise rebuild from clamped moments
        if w.min() <= 1e-4 * max(w.max(), 1e-9) or w[0] + w[1] < w[2] * 1.002:
            w = np.maximum(w, 0.02 * w.max() + 1e-6)
            if w[0] + w[1] < w[2] * 1.002:
                w[2] = (w[0] + w[1]) / 1.002
            I = Vv @ np.diag(w) @ Vv.T; g['fixed'] = True
        g['c'], g['I'] = c, I
    return groups


# ================================================================================================ geometry helpers
def sole_rect(dump, rig, foot_body, tol):
    """Bounding rectangle (world x, y) of the lowest vertices riding on the foot body, and their height."""
    lows = [(n, d) for n, d in dump['aabb'].items() if 'low' in d and rig.body_of(n) == foot_body]
    zmin = min(d['low_z'] for n, d in lows)
    pts = np.array([q for n, d in lows if d['low_z'] < zmin + tol for q in d['low']])
    return pts[:, 0].min(), pts[:, 0].max(), pts[:, 1].min(), pts[:, 1].max(), zmin


def fmt(v, n=5):
    return ' '.join(('%.' + str(n) + 'f') % x for x in v)


# ================================================================================================ MJCF
def build_xml(desc, dump, rig, groups, soles, act=None, stand=None, weld=None, hull_z_add=0.0):
    name = desc['name']
    nf = len(rig.sides)
    ncon = 8 * nf + 16
    x = ['<mujoco model="%s">' % name,
         '  <compiler angle="degree" autolimits="true"/>',
         '  <option timestep="%.10f" gravity="0 0 -%.3f" integrator="implicitfast" cone="elliptic" impratio="10" iterations="10" ls_iterations="16"/>' % (DT, GRAV),
         '  <size nconmax="%d" njmax="%d"/>' % (ncon, 4 * ncon),
         '  <default>',
         '    <geom contype="1" conaffinity="0" friction="0.8 0.02 0.01" rgba="0.72 0.68 0.55 1"/>',
         '    <joint frictionloss="0"/>',
         '    <default class="foot"><geom type="box" rgba="0.1 0.1 0.1 1" solref="0.006 1" condim="3"/></default>',
         '    <default class="vis"><geom contype="0" conaffinity="0" group="1"/></default>',
         '  </default>',
         '  <asset><texture name="grid" type="2d" builtin="checker" rgb1=".32 .32 .33" rgb2=".26 .26 .27" width="512" height="512"/>',
         '    <material name="grid" texture="grid" texrepeat="1 1" texuniform="true" reflectance="0"/></asset>',
         '  <visual><global offwidth="1280" offheight="720"/><quality shadowsize="2048"/><headlight ambient=".4 .4 .4" diffuse=".45 .45 .45"/><map znear="0.01" zfar="200"/></visual>',
         '  <worldbody>',
         '    <light pos="6 -8 20" dir="-0.3 0.4 -1" diffuse=".35 .35 .35"/>',
         '    <geom name="floor" type="plane" size="0 0 1" contype="0" conaffinity="1" material="grid" friction="0.8 0.02 0.01"/>']
    children = {}
    for n in rig.sim[1:]:
        children.setdefault(rig.sim_parent(n), []).append(n)
    folded_boxes = desc.get('hull_boxes_max', 8)

    def inertial(n, ind):
        g = groups.get(n)
        o = rig.origin(n)
        if g is None:      # a pin with no mesh of its own: a nominal mass so the body is valid
            return ind + '<inertial pos="0 0 0" mass="1.0" diaginertia="0.05 0.05 0.05"/>'
        I = g['I']; c = g['c'] - o
        return ind + '<inertial pos="%s" mass="%.3f" fullinertia="%.4f %.4f %.4f %.4f %.4f %.4f"/>' % (
            fmt(c), g['m'], I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2])

    def proxies(n, ind):
        """Collision boxes: bounding boxes of the heaviest bones folded into this body."""
        g = groups.get(n)
        if g is None:
            return
        o = rig.origin(n)
        if n == rig.hull:
            cand = sorted(((m, b) for b, m in g['bones'].items() if b in dump['aabb']), reverse=True)[:folded_boxes]
            for i, (m, b) in enumerate(cand):
                if m < 0.01 * g['m']:
                    continue
                lo, hi = np.array(dump['aabb'][b]['lo']), np.array(dump['aabb'][b]['hi'])
                x.append(ind + '<geom name="hull_%s" type="box" pos="%s" size="%s" rgba="%s"/>' % (
                    b.replace('.', '_'), fmt((lo + hi) / 2 - o, 3), fmt(np.maximum((hi - lo) / 2, 0.02), 3), '0.62 0.58 0.46 1' if i % 2 == 0 else '0.42 0.42 0.38 1'))

    def emit(n, depth):
        ind = '      ' + '  ' * depth
        o = rig.origin(n)
        po = rig.origin(rig.sim_parent(n))
        x.append(ind + '<body name="%s" pos="%s">' % (n, fmt(o - po)))
        x.append(inertial(n, ind + '  '))
        lo, hi = rig.limit(n)
        b = rig.base(n)
        arm_, damp = (act['armature'][b], act['damping'][b]) if act else (10.0, 50.0)
        x.append(ind + '  <joint name="%s" axis="%s" range="%g %g" armature="%.3f" damping="%.3f"/>' % (n, fmt(rig.axis(n), 6), lo, hi, arm_, damp))
        kids = children.get(n, [])
        for k in kids:      # the link to the next joint, as a capsule
            d = rig.origin(k) - o
            L = np.linalg.norm(d)
            if L > 0.25:
                r = float(np.clip(0.11 * L, 0.06, 0.30))
                x.append(ind + '  <geom type="capsule" fromto="%s %s" size="%.3f" rgba="0.45 0.45 0.42 1"/>' % (fmt(d * 0.12, 4), fmt(d * 0.88, 4), r))
            else:
                x.append(ind + '  <geom class="vis" type="sphere" pos="0 0 0" size="0.09" rgba="0.2 0.2 0.2 1"/>')
        if n in soles:
            x0, x1, y0, y1, z = soles[n]
            S = rig.side(n)
            h = 0.03
            c = np.array([(x0 + x1) / 2, (y0 + y1) / 2, z + h]) - o
            x.append(ind + '  <geom name="foot.%s" class="foot" pos="%s" size="%.4f %.4f %.4f"/>' % (S, fmt(c), (x1 - x0) / 2, (y1 - y0) / 2, h))
            cs = np.array([(x0 + x1) / 2, (y0 + y1) / 2, z]) - o
            x.append(ind + '  <site name="foot.%s" pos="%s" size="0.03"/>' % (S, fmt(cs)))
            for i, (px, py) in enumerate(((x0, y0), (x1, y0), (x1, y1), (x0, y1))):
                x.append(ind + '  <site name="sole.%s.%d" pos="%s" size="0.02" rgba="1 0.5 0 1"/>' % (S, i, fmt(np.array([px, py, z]) - o)))
            # the ankle block above the sole, visual
            x.append(ind + '  <geom class="vis" type="capsule" fromto="0 0 0 %s" size="0.07" rgba="0.3 0.3 0.3 1"/>' % fmt(np.array([0, 0, z + 2 * h]) - np.array([0, 0, o[2]]), 4))
        for k in kids:
            emit(k, depth + 1)
        x.append(ind + '</body>')

    ho = rig.origin(rig.hull)
    x.append('    <body name="hull" pos="%s">' % fmt(ho + np.array([0, 0, hull_z_add])))
    x.append('      <freejoint name="root"/>')
    x.append(inertial(rig.hull, '      '))
    proxies(rig.hull, '      ')
    for k in children.get(rig.hull, []):
        emit(k, 0)
    x.append('    </body>')
    x.append('  </worldbody>')
    eq = []
    for b, (drv, ratio) in rig.coupled.items():
        for S in rig.sides:
            eq.append('    <joint joint1="%s.%s" joint2="%s.%s" polycoef="0 %g 0 0 0" solref="0.005 1"/>' % (b, S, drv, S, ratio))
    if weld:
        eq.append('    <weld body1="%s" solref="0.005 1"/>' % weld)
    if eq:
        x += ['  <equality>'] + eq + ['  </equality>']
    x.append('  <actuator>')
    order = joint_order(rig)
    for n in order:
        b = rig.base(n)
        lo, hi = rig.limit(n)
        if b in rig.coupled:        # the linkage drives it; the trainer wants one actuator per hinge, so this one does nothing
            x.append('    <position name="%s" joint="%s" kp="1" kv="0" forcerange="-1 1" ctrlrange="%.4f %.4f"/>' % (n, n, math.radians(lo), math.radians(hi)))
            continue
        lo, hi = lo - SAT_DEG, hi + SAT_DEG     # targets may pass the stop by the servo's saturation angle, so full torque is there at the stop
        kp, kv, tq = (act['kp'][b], act['kd'][b], act['torque'][b]) if act else (5e4, 5e3, 5e3)
        x.append('    <position name="%s" joint="%s" kp="%.1f" kv="%.1f" forcerange="%.1f %.1f" ctrlrange="%.4f %.4f"/>' % (
            n, n, kp, kv, -tq, tq, math.radians(lo), math.radians(hi)))
    x.append('  </actuator>')
    if stand is not None:
        q = stand.get('qpos', [0.0] * len(order))
        x.append('  <keyframe><key name="stand" qpos="%s 1 0 0 0 %s" ctrl="%s"/></keyframe>' % (
            fmt(ho + np.array([0, 0, stand.get('dz', 0.0)]), 4), ' '.join('%.6f' % v for v in q), ' '.join('%.6f' % v for v in stand['ctrl'])))
    x.append('</mujoco>')
    return '\n'.join(x)


def joint_order(rig):
    """Depth-first, as MuJoCo numbers the joints of the nested bodies."""
    children = {}
    for n in rig.sim[1:]:
        children.setdefault(rig.sim_parent(n), []).append(n)
    out = []

    def walk(n):
        out.append(n)
        for k in children.get(n, []):
            walk(k)
    for k in children.get(rig.hull, []):
        walk(k)
    return out


# ================================================================================================ actuator sizing
def settle(xml, seconds, total_mass, contact=True):
    import mujoco
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    kp = 8.0e3 * total_mass                         # stiff: the ring crab pilot's 2e7 at 2.6 t, scaled with mass
    for i in range(m.nu):
        if m.actuator_gainprm[i, 0] == 1.0:         # the do-nothing actuators of coupled joints stay as they are
            continue
        m.actuator_gainprm[i, 0] = kp; m.actuator_biasprm[i, 1] = -kp; m.actuator_biasprm[i, 2] = -0.1 * kp
        m.actuator_forcerange[i] = (-1e12, 1e12)
    m.dof_armature[6:] = kp * (2 * DT) ** 2
    if not contact:
        m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    mujoco.mj_resetData(m, d)
    for _ in range(int(seconds / DT)):
        mujoco.mj_step(m, d)
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(m.nu)]
    return {n: float(d.actuator_force[i]) for i, n in enumerate(names)}, m, d


def size_actuators(desc, dump, rig, groups, soles, dz=0.0):
    total = sum(g['m'] for g in groups.values())
    W = total * GRAV
    nf = len(rig.sides)
    stat, m, d = settle(build_xml(desc, dump, rig, groups, soles, hull_z_add=dz), 6.0, total)
    stand_tilt = float(np.degrees(2 * np.arccos(min(1.0, abs(d.qpos[3])))))
    types = [b for b in desc['leg_chain'] if b not in rig.coupled]
    worst = {b: max(abs(v) for n, v in stat.items() if rig.base(n) == b) for b in types}
    single = {}
    if nf == 2:
        for S in rig.sides:
            st1, _, _ = settle(build_xml(desc, dump, rig, groups, soles, weld=desc['foot']['body'] + '.' + S, hull_z_add=dz), 4.0, total, contact=False)
            for n, v in st1.items():
                if rig.side(n) == S and rig.base(n) in types:
                    single[rig.base(n)] = max(single.get(rig.base(n), 0.0), abs(v))
    share = W / nf
    floor, cap = {}, {}
    for b in types:
        n = b + '.' + rig.sides[0]
        fb = desc['foot']['body'] + '.' + rig.sides[0]
        x0, x1, y0, y1, z = soles[fb]
        a, o = rig.axis(n), rig.origin(n)
        corners = [np.array(c) for c in ((x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z))]
        D = max(np.linalg.norm(np.cross(c - o, a)) for c in corners)
        floor[b] = FLOOR_K * share * D
        # what the ground can feed into this joint with the whole weight on one sole: the weight acting at the worst
        # sole corner plus friction (0.8 x weight) in the worst horizontal direction there
        zc = np.array([0, 0, 1.0])
        cap[b] = W * max(abs(a.dot(np.cross(c - o, zc))) + 0.8 * np.linalg.norm(np.cross(a, c - o)[:2]) for c in corners)
    torque, rule = {}, {}
    for b in types:
        cands = {'%.1f x standing' % MARGIN: MARGIN * worst[b], 'sideways-force floor': floor[b]}
        if single:
            cands['%.1f x one-foot hold' % SS_MARGIN] = SS_MARGIN * single[b]
        rule[b] = max(cands, key=cands.get)
        t = cands[rule[b]]
        if t > cap[b]:
            t = cap[b]; rule[b] = 'ground-reaction cap (' + rule[b] + ' asked for more)'
        torque[b] = float(max(10.0, round(t, -1)))
    kp = {b: torque[b] / math.radians(SAT_DEG) for b in types}
    kd = {b: KD_RATIO * kp[b] for b in types}
    armature = {b: kp[b] * (2 * DT) ** 2 for b in types}        # keeps the servo's natural frequency x timestep at 0.5 or less
    damping = {b: 1e-4 * kp[b] for b in types}
    for b in rig.coupled:
        armature[b] = armature[rig.coupled[b][0]] * 0.1; damping[b] = damping[rig.coupled[b][0]]
    act = dict(torque=torque, kp=kp, kd=kd, armature=armature, damping=damping)
    order = joint_order(rig)
    ctrl = [0.0 if rig.base(n) in rig.coupled else stat[n] / kp[rig.base(n)] for n in order]
    return act, dict(static=stat, static_worst=worst, single_hold=single, floor=floor, cap=cap, rule=rule, share_N=share, settle_tilt_deg=stand_tilt), ctrl


# ================================================================================================ config
def write_config(desc, rig, info, path):
    """A starting config for train.py in the ring crab's layout. Lengths scale with the hip height, impulses with mass."""
    H = info['hull_z']
    M = info['total_kg']
    nf = len(rig.sides)
    biped = nf == 2
    hw = info['sole_half_width']
    leg_len = info['hip_z']            # the length scale: hip height above the ground
    v = round(0.10 * math.sqrt(GRAV * leg_len), 2) if biped else round(0.05 * math.sqrt(GRAV * leg_len), 2)
    if biped:
        period = round(2.2 * math.sqrt(leg_len / 1.0), 1); swing = 0.30
        offs = {rig.sides[0]: 0.0, rig.sides[1]: 0.5}
    else:
        period = round(4.0 * math.sqrt(leg_len / 1.4), 1); swing = 0.15
        offs = {'FR': 0.0, 'RR': 0.25, 'FL': 0.5, 'RL': 0.75}
        offs = {S: offs.get(S, i / nf) for i, S in enumerate(rig.sides)}
    low = info['lowest_body_z']
    c = desc.get('config', {})
    L = []
    A = L.append
    A('# %s, Earth gravity. Written by export/export_robot.py from export/robots/%s.json (commit %s). NOT trained yet:' % (desc['name'], desc['name'], desc['commit']))
    A('# the gait, command and reward numbers are the ring crab\'s, scaled by hip height (%.2f m) and mass (%.0f kg); expect to tune them.' % (leg_len, M))
    for n in c.get('notes', []):
        A('# ' + n)
    A('seed: 1'); A('num_envs: 4096'); A('iterations: 1500'); A('env:')
    A('  gravity: 9.81            # m/s^2')
    A('  actuator_scale: 1.0      # multiplies kp, kd and the torque limits in the model file')
    A('  substeps: 10             # physics steps (model timestep 1/480 s) per control step -> 48 Hz control')
    A('  episode_seconds: 20')
    A('  action_scale: %.2f       # rad of joint target per unit action, around the standing targets' % c.get('action_scale', 0.4))
    A('  target_filter: 0.7')
    A('  contact_tol: %.3f       # m above rest height that still counts as a planted foot (site at the sole centre)' % (0.012 * max(1.0, leg_len / 1.4)))
    A('  pad_radius: %.2f         # m: the trainer treats a foot as a point with this radius; here the sole\'s half width%s' % (hw, ' (the real sole is %.2f x %.2f m)' % tuple(info['sole_size']) ))
    A('  max_tilt_deg: %d' % (30 if biped else 40))
    A('  min_hull_z: %.2f         # hull origin (rig bone "%s") stands at %.2f m' % (0.6 * H, rig.hull, H))
    A('  min_body_z: %.2f         # every leg body\'s origin must stay above this; the lowest (ankle) rests at %.2f m' % (0.45 * low, low))
    A('  stance_shift: [0.0, 0.0, 0.0]   # leave at zero%s' % ('; the trainer\'s stance shift solves each joint on its own and would fight the leg linkage' if rig.coupled else ''))
    A('  nconmax: %d              # four corner contacts per flat foot' % (8 * nf + 16))
    A('  njmax: %d' % (4 * (8 * nf + 16)))
    A('gait:')
    A('  period: %.1f              # s per cycle' % period)
    A('  swing_fraction: %.2f     # of the cycle each foot is in the air' % swing)
    A('  clearance: %.2f          # m' % round(0.06 * leg_len, 2))
    A('  phase_offsets: {%s}' % ', '.join('%s: %s' % (k, v_) for k, v_ in offs.items()))
    A('commands:')
    A('  vx: %.2f                 # m/s forward/back' % v)
    A('  vy: %.2f                 # m/s sideways' % (0.5 * v if biped else 1.2 * v))
    A('  wz: %.2f                 # rad/s' % (0.10 if biped else 0.15))
    A('  deadband: %.2f' % round(0.2 * v, 3)); A('  stand: 0.15              # share of standing commands'); A('  single_axis: 0.45')
    A('  resample: [6.0, 12.0]'); A('  track_tau: 2.0           # s, running mean of hull velocity that is tracked')
    A('randomise:'); A('  friction: [0.6, 1.1]'); A('  joint_noise: %.2f' % (0.03 if biped else 0.05)); A('  push_interval: [6.0, 14.0]')
    A('  push_impulse: %.0f     # N s on the hull (ring crab: 3000 N s at 2659 kg, scaled by mass%s)' % (M * 3000 / 2659 * (0.5 if biped else 1.0), ', halved for two legs' if biped else ''))
    A('  push_seconds: 0.2'); A('rewards:')
    A('  track_sigma: [%.2f, 0.12]' % max(0.08, 0.75 * v)); A('  slip_clip: 0.1')
    A('  margin_target: %.2f      # m the centre of mass should stay inside the support (feet are points + pad_radius in the trainer)' % (0.10 if not biped else 0.0))
    A('  height_offset: 0.0'); A('  weights:                 # per second, except fall (once)')
    w = dict(track_lin=3.0, track_yaw=2.5, track_now=0.5, upright=-3.0, height=-20.0, hull_vz=-1.0, hull_wxy=-0.5, hull_acc=-0.01, action_rate=-0.3,
             action_acc=-0.1, joint_vel=-0.01, joint_acc=-0.00002, torque=-0.05, joint_limit=-20.0, slip=-15.0, slip_lin=0.0, swing_contact=-2.0,
             stance=1.0, swing=4.0, unsched_air=-1.5, touchdown=-2.0, com_margin=-5.0, pose=-1.0, stand_still=-5.0, fall=-20.0)
    if biped:
        w['com_margin'] = 0.0      # a walking biped's centre of mass is outside the standing foot by design; the term would forbid stepping
    for k, v_ in w.items():
        A('    %s: %s' % (k, ('%.6f' % v_).rstrip('0').rstrip('.') if v_ else '0.0'))
    A('ppo:'); A('  steps_per_iter: 48'); A('  epochs: 5'); A('  minibatches: 4'); A('  gamma: 0.995'); A('  lam: 0.95'); A('  clip: 0.2'); A('  lr: 0.0003')
    A('  target_kl: 0.01'); A('  entropy: 0.004'); A('  min_log_std: -1.9'); A('  value_coef: 1.0'); A('  hidden: [256, 256, 128]'); A('  init_std: 0.4')
    A('rollouts:                  # recorded with the final policy; saved at 24 fps')
    A('  forward:  {seconds: 10, cmd: [%.2f, 0.0, 0.0]}' % v)
    A('  sideways: {seconds: 10, cmd: [0.0, %.2f, 0.0]}' % (0.5 * v if biped else 1.2 * v))
    A('  turn:     {seconds: 8,  cmd: [0.0, 0.0, %.2f]}' % (0.10 if biped else 0.15))
    A('  shove:    {seconds: 8,  cmd: [0.0, 0.0, 0.0], push: {at: 2.0, impulse: [0.0, %.0f, 0.0], seconds: 0.2}}' % (M * 12000 / 2659 * (0.25 if biped else 1.0)))
    open(path, 'w').write('\n'.join(L) + '\n')


# ================================================================================================ main
def export(robot, config=True):
    import mujoco
    desc, dump = load(robot)
    rig = Rig(desc, dump)
    for n in rig.sim:
        assert np.allclose(rig.rest[n][:3, :3], np.eye(3), atol=1e-6) or n != rig.hull, 'hull rest frame must be world-aligned'
    acc, unknown = apply_mass_rule(desc, dump, rig)
    groups = aggregate(acc, rig)
    tol = float(desc['foot'].get('sole_tol', 0.03))
    soles = {}
    for S in rig.sides:
        fb = desc['foot']['body'] + '.' + S
        soles[fb] = desc['foot'].get('rect', {}).get(S) or sole_rect(dump, rig, fb, tol)
    dz = -min(v[4] for v in soles.values())          # a rig whose rest pose has the soles off z = 0: the simulator stands it on the ground
    if abs(dz) < 1e-4:
        dz = 0.0
    act, sizing, ctrl = size_actuators(desc, dump, rig, groups, soles, dz)
    stand = dict(ctrl=ctrl, dz=dz)
    xml = build_xml(desc, dump, rig, groups, soles, act=act, stand=stand, hull_z_add=dz)
    out_dir = os.path.join(ROOT, 'model', robot)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, robot + '.xml')
    open(path, 'w').write(xml)
    m = mujoco.MjModel.from_xml_path(path)
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)
    total = float(m.body_mass.sum())
    com = (d.subtree_com[1] - np.array([0, 0, dz])).tolist()        # in the rig's rest coordinates, as the notes give it
    order = joint_order(rig)
    names_j = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(1, m.njnt)]
    names_a = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(m.nu)]
    assert names_j == order == names_a, 'joint and actuator order must match'
    fb0 = desc['foot']['body'] + '.' + rig.sides[0]
    x0, x1, y0, y1, z = soles[fb0]
    first = rig.chain[rig.sides[0]]
    leg_len = float(sum(np.linalg.norm(rig.origin(b) - rig.origin(a)) for a, b in zip(first[:-1], first[1:])))
    ref = dict(desc['ref'])
    if 'bone_table' in ref:          # the build's own per-bone table (mass, centre of mass in the bone's rest frame)
        tb = json.load(open(os.path.join(HERE, desc['src'], ref['bone_table'])))['bones']
        mt = sum(v['mass'] for b, v in tb.items() if b in rig.rest)
        ref['com'] = (sum(v['mass'] * (rig.rest[b] @ np.array(list(v['local']) + [1.0]))[:3] for b, v in tb.items() if b in rig.rest) / mt).round(4).tolist()
        ref['table_total_kg'] = mt
    info = dict(
        robot=robot, commit=desc['commit'], blend=os.path.basename(dump['blend']), arm_rest_vs_rig_mm=dump['arm_rest']['sim_max_mm'],
        total_kg=total, com_rest=com, ref_total_kg=ref['total_kg'], ref_com=ref['com'], ref_from=ref.get('from', ''),
        mass_error_pct=100 * (total - ref['total_kg']) / ref['total_kg'], com_error_m=(np.array(com) - np.array(ref['com'])).tolist(),
        bodies={mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i): float(m.body_mass[i]) for i in range(1, m.nbody)},
        njoint_hinge=int(m.njnt - 1), nu=int(m.nu), actuators=names_a,
        joints={n: dict(axis=[round(float(v), 6) for v in rig.axis(n)], range_deg=list(rig.limit(n)), rig_state_key=rig.key(n),
                        drive=('coupled to %s x %g (linkage; do-nothing actuator)' % tuple(rig.coupled[rig.base(n)]) if rig.base(n) in rig.coupled
                               else 'passive in the build, powered here' if rig.base(n) in rig.passive else 'powered')) for n in order},
        static_torque=sizing['static'], static_worst=sizing['static_worst'], single_foot_hold_torque=sizing['single_hold'],
        sideways_force_floor=sizing['floor'], ground_reaction_cap=sizing['cap'], torque_rule=sizing['rule'], torque_limit=act['torque'], kp=act['kp'], kd=act['kd'],
        armature=act['armature'], joint_damping=act['damping'],
        margin=MARGIN, single_support_margin=SS_MARGIN, floor_factor=FLOOR_K, saturation_deg=SAT_DEG,
        stand_ctrl=ctrl, hip_z=float(rig.origin(first[0])[2] + dz), hull_z=float(rig.origin(rig.hull)[2] + dz), ground_offset_z=dz, leg_length=leg_len,
        lowest_body_z=float(min(rig.origin(n)[2] for n in rig.sim[1:]) + dz),
        soles={k: dict(x=[v[0], v[1]], y=[v[2], v[3]], z=v[4]) for k, v in soles.items()},
        sole_size=[x1 - x0, y1 - y0], sole_half_width=float(min(x1 - x0, y1 - y0) / 2), track_width=float(abs(rig.origin(first[-1])[1]) * 2),
        unknown_materials=unknown, inertia_repaired=[k for k, g in groups.items() if g['fixed']],
        folded={('hull' if g == rig.hull else g): sorted(a['bones'], key=lambda b: -a['bones'][b]) for g, a in groups.items()},
        heaviest_bones=sorted(((round(m_), b) for g in groups.values() for b, m_ in g['bones'].items()), reverse=True)[:12])
    json.dump(info, open(os.path.join(out_dir, robot + '_model_info.json'), 'w'), indent=1)
    if config:
        write_config(desc, rig, info, os.path.join(ROOT, 'configs', robot + '_earth.yaml'))
    print('%s: %.0f kg (notes %.0f, %+.1f %%), com %s (notes %s)' % (robot, total, ref['total_kg'], info['mass_error_pct'], np.round(com, 3), ref['com']))
    print('  bodies %d, hinges %d, actuators %d; sole %.2f x %.2f m at z %.3f; unknown materials %s; inertia repaired %s' % (
        m.nbody - 1, m.njnt - 1, m.nu, x1 - x0, y1 - y0, z, unknown, info['inertia_repaired']))
    print('  standing torque (N m):', {k: round(v) for k, v in sizing['static_worst'].items()})
    if sizing['single_hold']:
        print('  one-foot hold (N m):  ', {k: round(v) for k, v in sizing['single_hold'].items()})
    print('  torque limits (N m):  ', {k: round(v) for k, v in act['torque'].items()})
    print('  rule:', sizing['rule'])
    return info


if __name__ == '__main__':
    export(sys.argv[1], config='--no-config' not in sys.argv)
