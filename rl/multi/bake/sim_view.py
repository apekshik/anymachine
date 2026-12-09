"""Simulator view of one recorded rollout at a chosen size, and the camera it used (for the side-by-side). Plain Python
(the pilot's .venv: mujoco, imageio); CPU forward kinematics from the recorded qpos, no physics, no training. After
multi/rerender.py, with the camera written out so Blender can stand in the same place.

    python multi/bake/sim_view.py <model xml> <rollout npz> <out frames dir> <camera json> --height H --size-ref D
            [--size 960x1000] [--az 118.8] [--el -9.9]

The camera rides beside the smoothed hull path (0.6 s Gaussian), looking at half the machine's height.
Planted soles are drawn green, soles in part contact orange (as rerender.py).
"""
import sys, os, json, math
import numpy as np
import mujoco, imageio

a = sys.argv[1:]
opt = lambda k, d: a[a.index(k) + 1] if k in a else d
model, npz, fdir, camjson = a[0], a[1], a[2], a[3]
W, H = [int(x) for x in opt('--size', '960x1000').split('x')]
HT = float(opt('--height', 4.0)); D = float(opt('--size-ref', HT))
az, el = float(opt('--az', 118.8)), float(opt('--el', -9.9))        # the three-quarter tracking shot's direction (0.55, -1, 0.2)
m = mujoco.MjModel.from_xml_path(model)
m.vis.global_.offwidth = max(m.vis.global_.offwidth, W); m.vis.global_.offheight = max(m.vis.global_.offheight, H)
m.vis.headlight.ambient[:] = 0.55; m.vis.headlight.diffuse[:] = 0.6
d = mujoco.MjData(m)
r = mujoco.Renderer(m, H, W)
fovy = float(m.vis.global_.fovy)
dist = 1.42 * D / (2 * math.tan(math.radians(fovy) / 2))
cam = mujoco.MjvCamera(); cam.distance = dist; cam.elevation = el; cam.azimuth = az
fwd = np.array([math.cos(math.radians(el)) * math.cos(math.radians(az)), math.cos(math.radians(el)) * math.sin(math.radians(az)), math.sin(math.radians(el))])
z = np.load(npz, allow_pickle=True)
Q = np.array(z['qpos'], dtype=float); n = len(Q); fps = int(z['fps'])
sig = 0.6 * fps
sm = np.zeros((n, 2))
for i in range(n):
    j = np.arange(max(0, i - int(3 * sig)), min(n, i + int(3 * sig) + 1))
    w = np.exp(-0.5 * ((j - i) / sig) ** 2); sm[i] = (Q[j, :2] * w[:, None]).sum(0) / w.sum()
names = [str(x) for x in z['foot_names']]
gid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, 'foot.' + n_) for n_ in names]
nd = z['ndown'] if 'ndown' in z else None
os.makedirs(fdir, exist_ok=True)
C = dict(size=[W, H], fovy_deg=fovy, az=az, el=el, dist=dist, pos=[], lookat=[])
for i, q in enumerate(Q):
    d.qpos[:] = q; mujoco.mj_forward(m, d)
    if nd is not None:
        for k, g in enumerate(gid):
            m.geom_rgba[g] = (0.1, 0.7, 0.2, 1) if nd[i, k] >= 4 else ((0.95, 0.55, 0.1, 1) if nd[i, k] > 0 else (0.1, 0.1, 0.1, 1))
    look = np.array([sm[i, 0], sm[i, 1], 0.47 * HT])
    cam.lookat[:] = look
    r.update_scene(d, cam)
    imageio.imwrite(os.path.join(fdir, '%04d.png' % (i + 1)), r.render())
    C['pos'].append([float(v) for v in look - dist * fwd]); C['lookat'].append([float(v) for v in look])
r.close()
json.dump(C, open(camjson, 'w'))
print('sim view', fdir, n, 'frames', W, H, 'fovy', fovy, 'dist', round(dist, 2))
