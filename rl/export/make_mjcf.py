"""Build the MuJoCo model of the ring crab from the build data. Plain Python + numpy (no Blender).

    python export/make_mjcf.py            -> model/ringcrab.xml, model/ringcrab_model_info.json

In:  src/layout.json (hip, knee, ankle, foot positions), src/mass.json (mass and centre of mass per bone: the
     authority), model/ringcrab_bodies.json (bone tree and inertia tensors from mesh volume, written by
     blender_dump_bodies.py; each bone's tensor is rescaled to the mass in mass.json).
Out: 17 rigid bodies (hull + 4 x hip, thigh, shin, lower), 16 hinge joints with the PARTS.md axes and limits,
     position actuators. Everything else (pistons, hoses, rings, claws, pods, head, mast) is folded into the body
     its bone hangs from.
"""
import json, os, sys
from math import atan2, sin, cos, radians, degrees, hypot
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
LAY = json.load(open(os.path.join(ROOT, 'src', 'layout.json')))
MASS = json.load(open(os.path.join(ROOT, 'src', 'mass.json')))
DUMP = json.load(open(os.path.join(ROOT, 'model', 'ringcrab_bodies.json')))

LEGS = (('FL', 1.0, 1.0), ('FR', 1.0, -1.0), ('RL', -1.0, 1.0), ('RR', -1.0, -1.0))
LIMITS = {'hip_yaw': (-35, 35), 'thigh': (-22, 30), 'shin': (-40, 40), 'lower': (-40, 40)}       # PARTS.md, degrees
BZ, HIP_X, HIP_Y, R0 = LAY['hip_z'], LAY['hip_x'], LAY['hip_y'], LAY['hip_offset']
SPLAY = radians(LAY['leg_splay_deg'])
P1, P2, P3 = LAY['knee'], LAY['ankle'], LAY['foot']
FOOT_R = P3[1]                                   # pad pivot height = radius of the foot sphere (contact under the ball pin)

# Actuators (invented; see README). Torque limit = MARGIN x the largest static torque of that joint type when standing
# on four feet in Earth gravity; filled in by a first pass (see main()).
MARGIN = 3.0
GRAV = 9.81


def Rz(a):
    c, s = cos(a), sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def sim_body_of(bone):
    """Nearest ancestor that is a simulated body."""
    b = bone
    while b is not None:
        base = b.split('.')[0]
        if base in ('hip_yaw', 'thigh', 'shin', 'lower') and '.' in b and b.split('.')[1] in ('FL', 'FR', 'RL', 'RR'):
            return b
        b = DUMP['bones'][b]['parent'] if b in DUMP['bones'] else None
    return 'hull'


def aggregate():
    groups = {}
    for bone, d in MASS['bones'].items():
        m, c = d['m'], np.array(d['c'])
        dm = DUMP['mass'].get(bone)
        I = np.array(dm['I']) * (m / dm['m']) if dm else np.zeros((3, 3))     # tensor shape from the mesh, mass from mass.json
        groups.setdefault(sim_body_of(bone), []).append((m, c, I, bone))
    out = {}
    for g, items in groups.items():
        m = sum(i[0] for i in items)
        c = sum(i[0] * i[1] for i in items) / m
        I = np.zeros((3, 3))
        for mi, ci, Ii, _ in items:
            r = ci - c
            I += Ii + mi * (r.dot(r) * np.eye(3) - np.outer(r, r))
        out[g] = dict(m=m, c=c, I=I, bones=[i[3] for i in items])
    return out


def inertial(d, origin, Rb):
    """<inertial> for a body whose frame is at `origin` with rotation Rb (world from body), rest pose."""
    c = Rb.T @ (d['c'] - origin)
    I = Rb.T @ d['I'] @ Rb
    return '<inertial pos="%.5f %.5f %.5f" mass="%.3f" fullinertia="%.4f %.4f %.4f %.4f %.4f %.4f"/>' % (
        *c, d['m'], I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2])


def build(torque=None, kp=None, kd=None, stand=None):
    A = aggregate()
    torque = torque or {k: 5000.0 for k in LIMITS}
    kp = kp or {k: 50000.0 for k in LIMITS}
    kd = kd or {k: 5000.0 for k in LIMITS}
    x = []
    x.append('<mujoco model="ringcrab">')
    x.append('  <compiler angle="degree" autolimits="true"/>')
    x.append('  <option timestep="%.10f" gravity="0 0 -%.3f" integrator="implicitfast" cone="elliptic" impratio="10" iterations="10" ls_iterations="16"/>' % (1 / 480, GRAV))
    x.append('  <size nconmax="24" njmax="96"/>')
    x.append('  <default>')
    x.append('    <geom contype="1" conaffinity="0" friction="0.8 0.02 0.01" rgba="0.75 0.7 0.55 1"/>')
    x.append('    <joint armature="10.0" damping="50" frictionloss="0"/>')
    x.append('    <default class="foot"><geom type="sphere" size="%.3f" rgba="0.1 0.1 0.1 1" solref="0.006 1" condim="3"/></default>' % FOOT_R)
    x.append('    <default class="vis"><geom contype="0" conaffinity="0" group="1"/></default>')
    x.append('  </default>')
    x.append('  <asset><texture name="grid" type="2d" builtin="checker" rgb1=".32 .32 .33" rgb2=".26 .26 .27" width="512" height="512"/>')
    x.append('    <material name="grid" texture="grid" texrepeat="1 1" texuniform="true" reflectance="0"/></asset>')
    x.append('  <visual><global offwidth="1280" offheight="720"/><quality shadowsize="2048"/><headlight ambient=".35 .35 .35" diffuse=".5 .5 .5"/></visual>')
    x.append('  <worldbody>')
    x.append('    <light pos="3 -4 8" dir="-0.3 0.4 -1" diffuse=".8 .8 .8"/>')
    x.append('    <geom name="floor" type="plane" size="0 0 1" contype="0" conaffinity="1" material="grid" friction="0.8 0.02 0.01"/>')
    O = np.array([0, 0, BZ])
    x.append('    <body name="hull" pos="0 0 %.4f">' % BZ)
    x.append('      <freejoint name="root"/>')
    x.append('      ' + inertial(A['hull'], O, np.eye(3)))
    # hull collision proxies (contact with the ground = fallen). Coordinates relative to the pelvis origin.
    def box(name, lo, hi, rgba='0.75 0.7 0.55 1'):
        c = [(a + b) / 2 for a, b in zip(lo, hi)]; h = [(b - a) / 2 for a, b in zip(lo, hi)]
        x.append('      <geom name="%s" type="box" pos="%.3f %.3f %.3f" size="%.3f %.3f %.3f" rgba="%s"/>' % (name, c[0], c[1], c[2] - BZ, *h, rgba))
    box('pelvis', (-0.55, -0.42, 0.95), (0.55, 0.42, 1.30), '0.2 0.2 0.2 1')
    box('core', (-0.80, -0.55, 1.34), (0.45, 0.55, 2.30))
    box('pod_L', (-2.05, 0.27, 1.72), (-0.80, 0.61, 2.40), '0.45 0.45 0.4 1')
    box('pod_R', (-2.05, -0.61, 1.72), (-0.80, -0.27, 2.40), '0.45 0.45 0.4 1')
    box('head', (0.42, -0.15, 1.62), (0.62, 0.15, 1.82), '0.1 0.1 0.1 1')
    rc = LAY['ring_centre']; rr = LAY['ring_r']
    for S, s in (('L', 1), ('R', -1)):
        x.append('      <geom name="ring_%s" type="cylinder" pos="%.3f %.3f %.3f" euler="0 90 0" size="%.3f 0.04" rgba="0.3 0.3 0.3 0.6"/>' % (S, rc[0], s * rc[1], rc[2] - BZ, rr + 0.04))
        cp = LAY['claw_pivot']
        x.append('      <geom name="claw_%s" type="box" pos="%.3f %.3f %.3f" size="0.3 0.06 0.35" rgba="0.75 0.7 0.55 1"/>' % (S, cp[0] + 0.1, s * cp[1], cp[2] - 0.25 - BZ))
    for Q, f, s in LEGS:
        a0 = atan2(s * cos(SPLAY), f * sin(SPLAY))
        Rb = Rz(a0)
        H = np.array([f * HIP_X, s * HIP_Y, BZ])
        er = Rb[:, 0]
        o_hip = H
        o_th = H + er * R0
        o_sh = H + er * P1[0] + np.array([0, 0, P1[1] - BZ])
        o_lo = H + er * P2[0] + np.array([0, 0, P2[1] - BZ])
        jr = lambda k: 'range="%g %g"' % LIMITS[k]
        x.append('      <body name="hip_yaw.%s" pos="%.5f %.5f 0" euler="0 0 %.6f">' % (Q, H[0], H[1], degrees(a0)))
        x.append('        ' + inertial(A['hip_yaw.' + Q], o_hip, Rb))
        x.append('        <joint name="hip_yaw.%s" axis="0 0 1" %s/>' % (Q, jr('hip_yaw')))
        x.append('        <geom type="cylinder" pos="0 0 -0.02" size="0.14 0.08" rgba="0.2 0.2 0.2 1"/>')
        x.append('        <body name="thigh.%s" pos="%.5f 0 0">' % (Q, R0))
        x.append('          ' + inertial(A['thigh.' + Q], o_th, Rb))
        x.append('          <joint name="thigh.%s" axis="0 1 0" %s/>' % (Q, jr('thigh')))
        x.append('          <geom type="capsule" fromto="0.05 0 0.01 %.4f 0 %.4f" size="0.10"/>' % (P1[0] - R0, P1[1] - BZ))
        x.append('          <body name="shin.%s" pos="%.5f 0 %.5f">' % (Q, P1[0] - R0, P1[1] - BZ))
        x.append('            ' + inertial(A['shin.' + Q], o_sh, Rb))
        x.append('            <joint name="shin.%s" axis="0 1 0" %s/>' % (Q, jr('shin')))
        x.append('            <geom type="capsule" fromto="0 0 0 %.4f 0 %.4f" size="0.08" rgba="0.3 0.3 0.3 1"/>' % (P2[0] - P1[0], P2[1] - P1[1]))
        x.append('            <body name="lower.%s" pos="%.5f 0 %.5f">' % (Q, P2[0] - P1[0], P2[1] - P1[1]))
        x.append('              ' + inertial(A['lower.' + Q], o_lo, Rb))
        x.append('              <joint name="lower.%s" axis="0 1 0" %s/>' % (Q, jr('lower')))
        dx, dz = P3[0] - P2[0], P3[1] - P2[1]
        x.append('              <geom type="capsule" fromto="0 0 0 %.4f 0 %.4f" size="0.055"/>' % (dx * 0.86, dz * 0.86))
        x.append('              <geom name="foot.%s" class="foot" pos="%.5f 0 %.5f"/>' % (Q, dx, dz))
        x.append('              <site name="foot.%s" pos="%.5f 0 %.5f" size="0.02"/>' % (Q, dx, dz))
        x.append('            </body>')
        x.append('          </body>')
        x.append('        </body>')
        x.append('      </body>')
    x.append('    </body>')
    x.append('  </worldbody>')
    x.append('  <actuator>')
    for Q, f, s in LEGS:
        for k in ('hip_yaw', 'thigh', 'shin', 'lower'):
            lo, hi = LIMITS[k]
            x.append('    <position name="%s.%s" joint="%s.%s" kp="%.1f" kv="%.1f" forcerange="%.1f %.1f" ctrlrange="%.4f %.4f"/>' % (
                k, Q, k, Q, kp[k], kd[k], -torque[k], torque[k], radians(lo), radians(hi)))
    x.append('  </actuator>')
    if stand is not None:      # the standing targets for the model's own gravity: rest pose held by the PD
        x.append('  <keyframe><key name="stand" qpos="0 0 %.4f 1 0 0 0 %s" ctrl="%s"/></keyframe>' % (BZ, ' '.join(['0'] * 16), ' '.join('%.6f' % v for v in stand)))
    x.append('</mujoco>')
    return '\n'.join(x), A


def main():
    import mujoco
    stiff = {k: 2.0e7 for k in LIMITS}
    xml, A = build(kp=stiff, kd={k: 2.0e6 for k in LIMITS})
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    # pass 1: static joint torques standing on four feet in Earth gravity (inverse dynamics with the feet pinned:
    # settle under stiff PD with no torque limit, read the actuator forces)
    for i in range(m.nu):
        m.actuator_forcerange[i] = (-1e6, 1e6)
    mujoco.mj_resetData(m, d)
    for _ in range(480 * 6):
        mujoco.mj_step(m, d)
    stat = {}
    for i in range(m.nu):
        n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
        stat[n] = float(d.actuator_force[i])
    worst = {k: max(abs(v) for n, v in stat.items() if n.split('.')[0] == k) for k in LIMITS}
    # torque limits: MARGIN x standing torque; the hip slew ring carries no gravity load when standing, so it is sized
    # to hold a sideways foot force of 0.6 x one leg's share of the weight at the foot's radius.
    leg_share = MASS['total_kg'] * GRAV / 4
    torque = {k: MARGIN * worst[k] for k in ('thigh', 'shin', 'lower')}
    torque['hip_yaw'] = 1.5 * 0.6 * leg_share * P3[0]
    torque = {k: float(round(v, -1)) for k, v in torque.items()}
    kp = {k: torque[k] / radians(3.0) for k in torque}                      # saturates at 3 degrees of error
    # damping ratio about 1 on the reflected inertia: hull mass on a lever for the leg-plane joints
    kd = {k: 0.12 * kp[k] for k in torque}
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(m.nu)]
    xml, A = build(torque, kp, kd, [stat[n] / kp[n.split('.')[0]] for n in names])
    out = os.path.join(ROOT, 'model', 'ringcrab.xml')
    open(out, 'w').write(xml)
    m = mujoco.MjModel.from_xml_path(out)
    d = mujoco.MjData(m)
    # stand targets: rest angle + static torque / kp, so the PD holds the rest pose under Earth gravity
    stand = [float((stat[mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i)] / kp[mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i).split('.')[0]])) for i in range(m.nu)]
    mujoco.mj_forward(m, d)
    tot = float(m.body_mass.sum())
    com = d.subtree_com[1].tolist()
    info = dict(total_kg=tot, com_rest=com, ref_total_kg=MASS['total_kg'], ref_com=MASS['com_rest'],
                bodies={mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i): float(m.body_mass[i]) for i in range(1, m.nbody)},
                njoint_hinge=int(m.njnt - 1), nu=int(m.nu), static_torque=stat, static_worst=worst,
                torque_limit=torque, kp=kp, kd=kd, margin=MARGIN, stand_ctrl=stand,
                actuators=[mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(m.nu)],
                folded={g: a['bones'] for g, a in A.items()})
    json.dump(info, open(os.path.join(ROOT, 'model', 'ringcrab_model_info.json'), 'w'), indent=1)
    print('mass %.1f kg (notes %.1f), com %s (notes %s)' % (tot, MASS['total_kg'], np.round(com, 3), MASS['com_rest']))
    print('bodies', m.nbody - 1, 'hinges', m.njnt - 1, 'actuators', m.nu)
    print('static torque by type (9.81, 4 feet):', {k: round(v) for k, v in worst.items()})
    print('torque limits:', torque, 'kp:', {k: round(v) for k, v in kp.items()})


if __name__ == '__main__':
    main()
