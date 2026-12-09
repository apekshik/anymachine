"""Record the final set of rollouts for a trained policy (no training; a handful of worlds for a minute), re-render the
clips with the planted soles coloured, and copy the policy beside them.

    python multi/record_final.py <robot> <run name> [<out name, default final>]

Reads multi/runs/<robot>/<run>/{policy.pt,config.yaml}; writes multi/runs/<robot>/<out>/{policy.pt,config.yaml,result.json,
rollouts/*.npz, rollouts/summary.json, rollouts/sim_<clip>.mp4 (recorder's own), rollouts/sim_<clip>_contact.mp4}.
Adds to the run's own rollouts: harder and fore-aft shoves, a backward walk, and a 20 s walk with a turn where the robot turns.
"""
import sys, os, subprocess, shutil, yaml, json

H = os.path.dirname(os.path.abspath(__file__))
robot, run = sys.argv[1], sys.argv[2]
out = sys.argv[3] if len(sys.argv) > 3 else 'final'
src = os.path.join(H, 'runs', robot, run); dst = os.path.join(H, 'runs', robot, out)
cfg = yaml.safe_load(open(os.path.join(src, 'config.yaml')))
ro = cfg['rollouts']; v = ro['forward']['cmd'][0]
ro['back'] = dict(seconds=8, cmd=[round(-0.5 * v, 3), 0.0, 0.0], lead=dict(seconds=4, cmd=[round(-0.5 * v, 3), 0.0, 0.0]))
for nm, dv in (('shove_side_06', [0.0, 0.6, 0.0]), ('shove_side_08', [0.0, 0.8, 0.0]), ('shove_front_04', [-0.4, 0.0, 0.0]), ('shove_back_04', [0.4, 0.0, 0.0])):
    ro[nm] = dict(seconds=8, cmd=[0.0, 0.0, 0.0], push=dict(at=2.0, dv=dv, seconds=0.2))
ro['shove_walk_05'] = dict(seconds=8, cmd=[v, 0.0, 0.0], lead=dict(seconds=5, cmd=[v, 0.0, 0.0]), push=dict(at=3.0, dv=[0.0, 0.5, 0.0], seconds=0.2))
os.makedirs(dst, exist_ok=True)
tmp = os.path.join(dst, 'config_in.yaml')
yaml.safe_dump(cfg, open(tmp, 'w'), sort_keys=False)
model = os.path.join(H, 'model', robot, robot + '.xml')
rc = subprocess.call([sys.executable, os.path.join(H, 'train.py'), '--model', model, '--config', tmp, '--out', dst, '--resume', os.path.join(src, 'policy.pt'), '--rollouts-only'],
                     stdout=open(os.path.join(dst, 'record.log'), 'w'), stderr=subprocess.STDOUT)
if rc:
    sys.exit('recording failed, see ' + os.path.join(dst, 'record.log'))
shutil.copy(os.path.join(src, 'policy.pt'), os.path.join(dst, 'policy.pt'))
json.dump(dict(policy_from=src), open(os.path.join(dst, 'source.json'), 'w'))
subprocess.call([sys.executable, os.path.join(H, 'rerender.py'), model, os.path.join(dst, 'rollouts'), '--suffix', '_contact'], stdout=subprocess.DEVNULL)
print('recorded', dst)
