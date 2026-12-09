"""Stand test and joint-direction pictures. python export/check_model.py [gravity]"""
import sys, os, json, numpy as np, mujoco, imageio
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
g = float(sys.argv[1]) if len(sys.argv) > 1 else 9.81
m = mujoco.MjModel.from_xml_path(os.path.join(ROOT, 'model', 'ringcrab.xml'))
m.opt.gravity[2] = -g
d = mujoco.MjData(m)
info = json.load(open(os.path.join(ROOT, 'model', 'ringcrab_model_info.json')))
d.ctrl[:] = m.key_ctrl[0] * (g / 9.81)
mujoco.mj_forward(m, d)
p0 = d.qpos.copy()
log = []
for i in range(480 * 20):
    mujoco.mj_step(m, d)
    if i % 480 == 479:
        log.append((d.qpos[:3].copy(), d.qpos[7:].copy()))
z = np.array([l[0] for l in log])
print('g=%.2f  hull after 1 s %s, after 20 s %s; drift 10..20 s: %.2f mm; sag %.1f mm' % (g, np.round(z[0], 4), np.round(z[-1], 4), 1000 * np.abs(z[-1] - z[9]).max(), 1000 * (p0[2] - z[-1][2])))
print('  joint error deg (max):', round(float(np.degrees(np.abs(log[-1][1]).max())), 2), ' max |torque|/limit: %.2f' % float(np.max(np.abs(d.actuator_force) / m.actuator_forcerange[:, 1])))
quat = d.qpos[3:7]; print('  tilt deg: %.2f' % np.degrees(2 * np.arccos(min(1, abs(quat[0])))))
if g == 9.81:
    r = mujoco.Renderer(m, 480, 640)
    cam = mujoco.MjvCamera(); cam.lookat[:] = (0, 0, 1.3); cam.distance = 8; cam.elevation = -15
    ims = []
    for label, az, ctrl in (('rest_front', 180, {}), ('rest_side', 90, {}), ('thigh+15_FL', 180, {'thigh.FL': 15}), ('shin+25_FL', 180, {'shin.FL': 25}),
                            ('lower+25_FL', 180, {'lower.FL': 25}), ('hip+25_FL', -90.01, {'hip_yaw.FL': 25})):
        mujoco.mj_resetData(m, d)
        for n, v in ctrl.items():
            j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n); d.qpos[m.jnt_qposadr[j]] = np.radians(v)
        mujoco.mj_forward(m, d)
        s = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, 'foot.FL')
        print('  %-14s foot.FL at %s' % (label, np.round(d.site_xpos[s], 3)))
        cam.azimuth = az
        if az < 0: cam.elevation = -89
        r.update_scene(d, cam); ims.append(r.render().copy())
    imageio.imwrite(os.path.join(ROOT, 'checks', 'model_poses.png'), np.vstack([np.hstack(ims[:3]), np.hstack(ims[3:])]))
