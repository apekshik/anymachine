"""Re-render simulator clips from recorded rollouts (CPU physics state + offscreen GL; no training, no GPU physics).

    python multi/rerender.py multi/model/redstar/redstar.xml multi/runs/redstar/r2t/rollouts [--az 115] [--size 960x540] [--suffix _side]

Writes sim_<clip><suffix>.mp4 beside each <clip>.npz at the rollout's own frame rate. Planted soles are drawn green,
soles in part contact orange.
"""
import sys, os, glob
import numpy as np
import mujoco, imageio

a = sys.argv[1:]
model, rdir = a[0], a[1]
opt = lambda k, d: a[a.index(k) + 1] if k in a else d
az = float(opt('--az', 115)); W, H = [int(x) for x in opt('--size', '960x540').split('x')]; suf = opt('--suffix', '')
m = mujoco.MjModel.from_xml_path(model)
m.vis.global_.offwidth = max(m.vis.global_.offwidth, W); m.vis.global_.offheight = max(m.vis.global_.offheight, H)
m.vis.headlight.ambient[:] = 0.55; m.vis.headlight.diffuse[:] = 0.6
d = mujoco.MjData(m)
r = mujoco.Renderer(m, H, W)
ext, cz = float(m.stat.extent), float(m.stat.center[2])
cam = mujoco.MjvCamera(); cam.distance = 0.6 + 1.15 * ext; cam.elevation = -8; cam.azimuth = az
for f in sorted(glob.glob(os.path.join(rdir, '*.npz'))):
    z = np.load(f, allow_pickle=True)
    if 'qpos' not in z or len(z['qpos']) < 2:
        continue
    names = [str(x) for x in z['foot_names']]
    gid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, 'foot.' + n) for n in names]
    out = os.path.join(rdir, 'sim_%s%s.mp4' % (os.path.splitext(os.path.basename(f))[0], suf))
    w = imageio.get_writer(out, fps=int(z['fps']), macro_block_size=None, quality=8)
    nd = z['ndown'] if 'ndown' in z else None
    for i, q in enumerate(z['qpos']):
        d.qpos[:] = q; mujoco.mj_forward(m, d)
        if nd is not None:
            for k, g in enumerate(gid):
                m.geom_rgba[g] = (0.1, 0.7, 0.2, 1) if nd[i, k] >= 4 else ((0.95, 0.55, 0.1, 1) if nd[i, k] > 0 else (0.1, 0.1, 0.1, 1))
        cam.lookat[:] = (q[0], q[1], 0.8 * cz)
        r.update_scene(d, cam); w.append_data(r.render())
    w.close(); print(out)
r.close()
