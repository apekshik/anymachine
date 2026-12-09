"""Does the trainer's own environment accept an exported model and config? No training: a few worlds, zero actions.

    python export/smoke_env.py <robot> [worlds=8] [seconds=6]

Builds rlpilot.env.WalkerEnv (MuJoCo Warp on the GPU, as train.py does) with the model and configs/<robot>_earth.yaml,
steps it with zero actions (the policy's "stand" output) and no pushes, and reports falls, NaNs, hull height and tilt.
"""
import sys, os, yaml, torch, math
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from rlpilot.env import WalkerEnv

robot = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 8; secs = float(sys.argv[3]) if len(sys.argv) > 3 else 6.0
cfg = yaml.safe_load(open(os.path.join(ROOT, 'configs', robot + '_earth.yaml')))
cfg['randomise']['push_impulse'] = 0.0
env = WalkerEnv(os.path.join(ROOT, 'model', robot, robot + '.xml'), cfg, N, device='cuda:0', seed=1)
env.eval_mode = True
env.cmd[:] = 0
obs = env.obs()
falls = 0; nan = 0
act = torch.zeros(N, env.num_act, device=env.device)
for t in range(int(secs / env.dt)):
    obs, rew, done, ex = env.step(act)
    env.cmd[:] = 0
    falls += int((done & ~ex['time_outs']).sum()); nan += int(ex['stats']['nan'])
tilt = torch.rad2deg(torch.acos((-env.grav_b[:, 2]).clamp(-1, 1)))
print('SMOKE %s: obs %d, act %d, feet %s, %d worlds x %.0f s of zero action: falls %d, nan %d, hull z %.3f (rest %.3f), tilt max %.2f deg, feet down %.2f, torque share max %.2f, reward/s %.2f' % (
    robot, env.num_obs, env.num_act, env.foot_names, N, secs, falls, nan, float(env.qpos[:, 2].mean()), env.hull_z0, float(tilt.max()),
    float(ex['stats']['contact'].float().mean()), float((env.act_force.abs() / env.tau_lim).max()), float(rew.mean() / env.dt)))
