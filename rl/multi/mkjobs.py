"""Write a jobs file for multi/client.py:  python mkjobs.py OUT.json  robot:name:minutes[:resume run]:key=val,key=val ..."""
import sys, json, os
H = os.path.dirname(os.path.abspath(__file__))
jobs = []
for spec in sys.argv[2:]:
    parts = spec.split(':', 4)
    robot, name, minutes = parts[0], parts[1], float(parts[2])
    resume = parts[3] if len(parts) > 3 and parts[3] else None
    sets = [x for x in (parts[4].split(';') if len(parts) > 4 and parts[4] else [])]
    j = dict(name=name, robot=robot, model=os.path.join(H, 'model', robot, robot + '.xml'), config=os.path.join(H, 'configs', robot + '_earth.yaml'),
             set=sets, seed=1, minutes=minutes)
    if resume:
        j['resume'] = os.path.join(H, 'runs', robot, resume, 'policy.pt')
    jobs.append(j)
json.dump(jobs, open(sys.argv[1], 'w'), indent=1)
print(len(jobs), 'jobs ->', sys.argv[1])
