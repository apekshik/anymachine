"""Write the render jobs for one running gait from its recorded rollouts (plain Python + numpy, no Blender).

    python bake/make_run_jobs.py <prefix> <rollouts dir> <out json> [--crawl forward|sideways]

<prefix> names the actions (A_RL_<Prefix>_Accel ...) and the jobs (<prefix>_accel ...). Jobs written:
  <prefix>_accel, _stop, _turn   camera riding beside the machine, mannequins every 9 m of path
  <prefix>_low                   the stop clip from a fixed camera 0.45 m above the ground, three-quarter front
  <prefix>_feet                  the accel clip, close on the feet
  sbs_run_<prefix>, sbs_crawl_<prefix>   run (accel clip) and crawl from one fixed side camera, 1280x400 each
"""
import sys, json, os
import numpy as np

prefix, rdir, out = sys.argv[1], sys.argv[2], sys.argv[3]
crawl = sys.argv[sys.argv.index('--crawl') + 1] if '--crawl' in sys.argv else 'forward'
P = '_'.join(x.capitalize() for x in prefix.split('_'))
Z = {n: np.load(os.path.join(rdir, n + '.npz'), allow_pickle=True) for n in ('accel', 'stop', 'turn')}
J = {}
r3 = lambda v: [round(float(x), 3) for x in v]


def heading(q):
    d = q[min(len(q) - 1, 72), :2] - q[0, :2]
    if np.linalg.norm(d) < 0.3:
        d = q[-1, :2] - q[0, :2]
    return d / max(np.linalg.norm(d), 1e-6)


for n in ('accel', 'stop', 'turn'):
    q = Z[n]['qpos']; t = heading(q); nl = np.array([-t[1], t[0]])
    d = np.array([*(0.38 * t - 1.0 * nl), 0.2])                      # from the right-hand side, a little ahead
    J['%s_%s' % (prefix, n)] = dict(action='A_RL_%s_%s' % (P, n.capitalize()), frames=int(len(q)), shot='track', dir=r3(d), dist=12.5, target_z=1.5,
                                    lead=r3([*(1.0 * t), 0.0]), people_side=3.4, people_every=9.0)
# low three-quarter view of the stop
q = Z['stop']['qpos']; t = heading(q); nl = np.array([-t[1], t[0]]); end = q[-1, :2]
cam = end + 6.0 * t - 3.6 * nl
J[prefix + '_low'] = dict(action='A_RL_%s_Stop' % P, frames=int(len(q)), shot='fixed', aim='follow', cam_pos=r3([*cam, 0.45]), target_z=1.55, lens=24,
                          people=[r3([*(end + 2.6 * t + 3.5 * nl), np.degrees(np.arctan2(-nl[1], -nl[0]))])])
# feet close-up, riding along
q = Z['accel']['qpos']; t = heading(q); nl = np.array([-t[1], t[0]])
J[prefix + '_feet'] = dict(action='A_RL_%s_Accel' % P, frames=int(len(q)), shot='track', dir=r3([*(0.25 * t - 1.0 * nl), 0.08]), dist=5.2, target_z=0.35, lens=30,
                           people_side=3.4, people_every=9.0)
# side by side: one fixed side camera, the run crossing the frame, the crawl hardly moving
n_sbs = min(int(len(q)), 192)
span = float(np.linalg.norm(q[n_sbs - 1, :2] - q[0, :2]))
width = max(16.0, min(span + 6.0, 34.0))                              # metres of path in view
dist = width / (2 * np.tan(np.radians(48.46 / 2)))                    # 40 mm lens on a 36 mm sensor
mid = q[0, :2] + t * (width / 2 - 3.0)
camp = mid - nl * dist
people = [r3([*(q[0, :2] + t * s + nl * 3.4), np.degrees(np.arctan2(-nl[1], -nl[0]))]) for s in np.arange(3.0, width - 4.0, 8.0)]
common = dict(shot='fixed', cam_pos=r3([*camp, 2.2]), cam_target=r3([*mid, 1.7]), lens=40, res=[1280, 400], people=people, frames=n_sbs)
J['sbs_run_' + prefix] = dict(common, action='A_RL_%s_Accel' % P)
J['sbs_crawl_' + prefix] = dict(common, action='A_RL_' + crawl.capitalize())
J['_note'] = dict(sbs_metres_in_view=round(width, 1), sbs_camera_distance_m=round(float(dist), 1), run_travel_m=round(span, 1), heading=r3(t))
json.dump(J, open(out, 'w'), indent=1)
print(json.dumps(J['_note']))
