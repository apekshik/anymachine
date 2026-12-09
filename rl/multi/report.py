"""Compact view of one or more runs: per rollout the numbers that decide "walks or not", and a per-foot contact strip.

    python multi/report.py multi/runs/redstar/r1a [more run folders] [--strip forward] [--sheet forward] [--train]

Contact strip: one character per frame (24 fps) and foot: '#' whole sole down, '+' part of the sole, '.' in the air.
--sheet NAME writes <run>/rollouts/sheet_NAME.png: 12 frames of the simulator clip side by side.
"""
import sys, os, json, csv
import numpy as np


def strip(npz, width=240):
    z = np.load(npz, allow_pickle=True)
    nd = z['ndown']; names = [str(x) for x in z['foot_names']]
    C = nd.max() if nd.size else 4
    out = []
    for k, f in enumerate(names):
        out.append('%3s ' % f + ''.join('#' if v >= max(C, 1) else ('+' if v > 0 else '.') for v in nd[:width, k]))
    return '\n'.join(out)


def sheet(run, name, n=12):
    import imageio.v2 as imageio
    from PIL import Image
    mp4 = os.path.join(run, 'rollouts', 'sim_%s.mp4' % name)
    fr = [f for f in imageio.get_reader(mp4)]
    idx = np.linspace(0, len(fr) - 1, n).astype(int)
    tiles = [Image.fromarray(fr[i]).resize((320, 180)) for i in idx]
    W = Image.new('RGB', (320 * 4, 180 * ((n + 3) // 4)))
    for i, t in enumerate(tiles):
        W.paste(t, (320 * (i % 4), 180 * (i // 4)))
    out = os.path.join(run, 'rollouts', 'sheet_%s.png' % name)
    W.save(out)
    return out


def main():
    args = sys.argv[1:]
    strips = [args[i + 1] for i, a in enumerate(args) if a == '--strip']
    sheets = [args[i + 1] for i, a in enumerate(args) if a == '--sheet']
    runs = [a for i, a in enumerate(args) if not a.startswith('--') and (i == 0 or args[i - 1] not in ('--strip', '--sheet'))]
    for run in runs:
        sp = os.path.join(run, 'rollouts', 'summary.json')
        print('==', run)
        jp = os.path.join(run, 'job.json')
        if os.path.exists(jp):
            j = json.load(open(jp))
            print('   ok %s  request %.0f s  train %.0f s  %s' % (j.get('ok'), j.get('request_wall_seconds') or 0, j.get('train_seconds') or 0, j.get('error') or ''))
        lp = os.path.join(run, 'log.csv')
        if os.path.exists(lp):
            rows = list(csv.DictReader(open(lp)))
            if rows:
                r = rows[-1]
                print('   train: it %s  %s min  ep %s s  falls/s %s  v %s  slip %s  std %s  r: track %s swing %s stance %s shift %s flat %s edge %s stub %s' % (
                    r['iter'], r['minutes'], r['ep_len_s'], r['falls_per_env_s'], r['speed'], r['slip_m_s'], r['std'], r.get('r_track_lin'), r.get('r_swing'),
                    r.get('r_stance'), r.get('r_shift_margin'), r.get('r_feet_flat'), r.get('r_edge_contact'), r.get('r_toe_stub')))
        if not os.path.exists(sp):
            print('   no rollouts'); continue
        S = json.load(open(sp))
        print('   %-11s %5s %6s %6s %6s %6s %5s %5s %6s %6s %6s %5s %5s %s' % ('rollout', 'fell', 'v', 'v/cmd', 'wz/cmd', 'comOut', '1sup', 'edge', 'slipmm', 'tqPk', 'copMin', 'roll', 'pitch', 'steps  lift'))
        for n, d in S.items():
            if d.get('frames', 0) < 2:
                print('   %-11s fell at %s' % (n, d.get('fell_at_s'))); continue
            print('   %-11s %5s %6s %6s %6s %3d/%-3d %5d %5d %6.1f %6.2f %6s %5.1f %5.1f %s %s' % (
                n, d['fell_at_s'] if d['fell_at_s'] is not None else '-', d.get('speed_forward_steady'), d.get('speed_ratio'), d.get('yaw_ratio'),
                d['frames_com_outside_exact'], d['frames'], d['frames_single_support'], d['frames_edge_contact'], d.get('slip_loaded_mean_mm_s') or d['slip_mean_mm_s'], d['peak_torque_ratio'],
                d.get('cop_min_margin'), max(abs(d['roll_deg'][0]), abs(d['roll_deg'][1])), max(abs(d['pitch_deg'][0]), abs(d['pitch_deg'][1])),
                list(d['steps_taken'].values()), list(d['foot_lift_max_m'].values())))
        for n in strips:
            f = os.path.join(run, 'rollouts', n + '.npz')
            if os.path.exists(f):
                print('   contact strip,', n); print(strip(f))
        for n in sheets:
            try:
                print('   sheet:', sheet(run, n))
            except Exception as ex:
                print('   sheet failed:', repr(ex))


if __name__ == '__main__':
    main()
