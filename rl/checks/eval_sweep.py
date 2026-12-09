"""Steady-speed sweep of a trained running policy: one short rollout per commanded speed, physical numbers per speed.

    python checks/eval_sweep.py runs/NAME [--speeds 1 2 3 4] [--axis x|y] [--seconds 8] [--out runs/NAME_sweep]

Uses train.py --rollouts-only with the run's own config; prints one line per speed and writes <out>/rollouts/summary.json.
"""
import argparse, json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
ap = argparse.ArgumentParser()
ap.add_argument('run'); ap.add_argument('--speeds', type=float, nargs='*', default=[1, 2, 3, 4]); ap.add_argument('--axis', default='x')
ap.add_argument('--seconds', type=float, default=8); ap.add_argument('--out'); ap.add_argument('--model', default='model/ringcrab.xml')
a = ap.parse_args()
out = a.out or a.run.rstrip('/\\') + '_sweep'
ro = {}
for v in a.speeds:
    cmd = [v, 0.0, 0.0] if a.axis == 'x' else [0.0, v, 0.0]
    ro['v%03d' % round(v * 100)] = dict(seconds=a.seconds, schedule=[[0.0, [0.0, 0.0, 0.0]], [0.25, cmd]])
r = subprocess.run([sys.executable, os.path.join(ROOT, 'train.py'), '--model', a.model, '--config', os.path.join(a.run, 'config.yaml'), '--out', out, '--rollouts-only',
                    '--resume', os.path.join(a.run, 'policy.pt'), '--no-video', '--set', 'rollouts=' + json.dumps(ro)], cwd=ROOT, capture_output=True, text=True)
if r.returncode:
    print(r.stdout[-2000:], r.stderr[-3000:]); sys.exit(1)
s = json.load(open(os.path.join(out, 'rollouts', 'summary.json')))
for n, d in s.items():
    if d.get('frames', 0) < 3:
        print(n, 'fell at', d.get('fell_at_s')); continue
    print('%s fell %s | top %.2f m/s Fr %.2f | GRF total %.1f foot %.1f xW other %.2f | flight %.2f duty %.2f T %s s stride %s m | pitch %s roll %s z %s | torque %.2f of limit at-limit %s | joint speed %s | power mean %s peak %s kW | joints %s' % (
        n, d['fell_at_s'], d['top_speed_1s_m_s'], d['froude'], d['grf_peak_total_x_weight'], d['grf_peak_foot_x_weight'], d['other_contact_peak_x_weight'],
        d['flight_fraction_when_fast'], d['duty_factor_when_fast'], d['stride_period_s'], d['stride_length_m'], d['pitch_deg'], d['roll_deg'], d['hull_z_range'],
        d['peak_torque_ratio'], max(d['torque_at_limit_share'].values()), d['joint_speed_peak_rad_s'], d['power_total_mean_when_fast_kW'], d['power_total_peak_kW'],
        {k: v[:2] for k, v in d['joint_range_deg'].items()}))
