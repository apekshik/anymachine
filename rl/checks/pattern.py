"""Print the contact pattern of recorded rollouts: one row per foot, '#' planted, '.' in the air (every 3rd frame)."""
import sys, json, numpy as np

d = sys.argv[1]
for n, v in json.load(open(d + '/summary.json')).items():
    print(n, v)
for n in ('sideways', 'forward', 'turn', 'shove'):
    z = np.load('%s/%s.npz' % (d, n))
    if len(z['qpos']) < 3:
        print(n, 'too short'); continue
    c, f = z['contact'], z['feet']
    print(n)
    for k, name in enumerate(z['foot_names']):
        print('  %s %s lift %.3f' % (name, ''.join('#' if x else '.' for x in c[::3, k]), f[:, k, 2].max() - 0.04))
    print('  out', ''.join('!' if m < 0 else ' ' for m in z['margin'][::3]))
