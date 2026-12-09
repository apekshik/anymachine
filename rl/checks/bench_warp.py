import time, sys, numpy as np, mujoco, warp as wp, mujoco_warp as mjw, torch
N = int(sys.argv[1])
m = mujoco.MjModel.from_xml_path('model/ringcrab.xml'); d = mujoco.MjData(m); mujoco.mj_forward(m, d)
wm = mjw.put_model(m)
wd = mjw.put_data(m, d, nworld=N, nconmax=16, njmax=64)
ctrl = wp.to_torch(wd.ctrl); qpos = wp.to_torch(wd.qpos)
print('ctrl', ctrl.shape, ctrl.device, 'qpos', qpos.shape)
t = time.time(); mjw.step(wm, wd); wp.synchronize(); print('first step (compile)', time.time() - t)
with wp.ScopedCapture() as cap:
    for _ in range(10): mjw.step(wm, wd)
g = cap.graph
t = time.time()
for i in range(100):
    ctrl[:] = 0.05 * torch.randn_like(ctrl)
    wp.capture_launch(g)
wp.synchronize(); dt = time.time() - t
print('N=%d: %.0f physics steps/s, %.0f control steps/s (10 substeps)' % (N, N * 1000 / dt, N * 100 / dt))
q = wp.to_torch(wd.qpos); print('hull z mean %.3f min %.3f nan %d' % (q[:, 2].mean(), q[:, 2].min(), torch.isnan(q).any()))
print('gpu mem torch %.2f GB' % (torch.cuda.memory_allocated() / 1e9)); import subprocess
print(subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader'], capture_output=True, text=True).stdout)
