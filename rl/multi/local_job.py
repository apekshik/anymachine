"""Run one job of a jobs file locally (tiny, to prove it starts):  python local_job.py JOBS.json INDEX OUT [extra train.py args]"""
import sys, json, subprocess, os
j = json.load(open(sys.argv[1]))[int(sys.argv[2])]
cmd = [sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'train.py'), '--model', j['model'], '--config', j['config'], '--out', sys.argv[3]]
for s in j['set']:
    cmd += ['--set', s]
if j.get('resume'):
    cmd += ['--resume', j['resume']]
sys.exit(subprocess.call(cmd + sys.argv[4:]))
