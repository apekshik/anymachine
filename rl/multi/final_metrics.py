"""The measurements asked for, per robot and rollout, from a run's rollouts (summary.json + *.npz).

    python multi/final_metrics.py OUT.json robot=multi/runs/<robot>/<run> [robot=run ...]

Per rollout: fell or not; forward speed over the steady half against the command; yaw rate against the command;
frames with the centre of mass outside the support polygon (exact polygon of the sole corners on the ground);
slip of loaded soles (feet carrying more than 20 % of the weight): mean speed and metres per foot; peak torque as a
share of the motor limit (powered joints only) and the 99th percentile per joint type; share of time a joint sits
within 0.5 degrees of a stop; hull roll and pitch extremes; frames in which the soles overlap in plan.
"""
import sys, os, json
import numpy as np


def one(run):
    S = json.load(open(os.path.join(run, 'rollouts', 'summary.json')))
    out = {}
    for name, d in S.items():
        if d.get('frames', 0) < 2:
            out[name] = dict(fell_at_s=d.get('fell_at_s'), frames=d.get('frames', 0)); continue
        z = np.load(os.path.join(run, 'rollouts', name + '.npz'), allow_pickle=True)
        lim = np.array([d['torque_limit_kNm'][str(n).split('.')[0]] * 1000 for n in z['joint_names']])
        pw = lim > 10.0
        sh = np.abs(z['hf_tau']) / lim
        types = [str(n).split('.')[0] for n in z['joint_names']]
        p99 = {}
        for i, t in enumerate(types):
            if pw[i]:
                p99[t] = max(p99.get(t, 0.0), float(np.percentile(sh[:, i], 99)))
        at_lim = {t: float(max(sh[:, [i for i, x in enumerate(types) if x == t]].max(1).__ge__(0.98).mean() for _ in [0])) for t in p99}
        out[name] = dict(
            seconds=round(d['frames'] / 24.0, 2), fell_at_s=d['fell_at_s'], cmd=d['cmd'],
            speed_forward_steady_m_s=d.get('speed_forward_steady'), speed_over_command=d.get('speed_ratio'),
            yaw_rate_steady_rad_s=d.get('yaw_rate_steady'), yaw_over_command=d.get('yaw_ratio'),
            frames=d['frames'], frames_com_outside_support=d['frames_com_outside_exact'], min_com_margin_m=d['min_com_margin_exact'],
            frames_single_support=d['frames_single_support'], frames_part_sole_contact=d['frames_edge_contact'],
            slip_loaded_mean_mm_s=d.get('slip_loaded_mean_mm_s'), slip_loaded_peak_mm_s=d.get('slip_loaded_peak_mm_s'),
            slip_loaded_m_per_foot=d.get('slip_loaded_m_per_foot'),
            peak_torque_share=round(float(sh[:, pw].max()), 2), torque_share_p99={k: round(v, 2) for k, v in p99.items()},
            time_at_torque_limit={k: round(v, 4) for k, v in at_lim.items()},
            joint_at_stop_share={k: v for k, v in d['joint_at_limit_share'].items()},
            joint_range_used_deg={k: v[:2] for k, v in d['joint_range_deg'].items()}, joint_range_deg={k: v[2:] for k, v in d['joint_range_deg'].items()},
            joint_speed_peak_rad_s=d['joint_speed_peak_rad_s'], joint_speed_limit_rad_s=d['joint_speed_limit_rad_s'],
            roll_deg=d['roll_deg'], pitch_deg=d['pitch_deg'], steps=d['steps_taken'], foot_lift_max_m=d['foot_lift_max_m'],
            grf_peak_foot_x_weight=d['grf_peak_foot_x_weight'], other_contact_peak_x_weight=d['other_contact_peak_x_weight'],
            frames_soles_overlap=d.get('frames_soles_overlap'), min_sole_gap_m=d.get('min_sole_gap_m'), travel_xy=d['travel_xy'], yaw_deg=d['yaw_deg'])
    return out


def main():
    res = {}
    for a in sys.argv[2:]:
        robot, run = a.split('=', 1)
        res[robot] = dict(run=os.path.abspath(run), rollouts=one(run))
    json.dump(res, open(sys.argv[1], 'w'), indent=1)
    for robot, r in res.items():
        print('==', robot, r['run'])
        print('   %-11s %5s %6s %6s %6s %8s %7s %7s %5s %5s %5s %5s %7s' % ('rollout', 'fell', 'v', 'v/cmd', 'wz/cmd', 'comOut', 'slip', 'slip m', 'tqPk', 'roll', 'pitch', 'ovlp', 'at stop'))
        for n, d in r['rollouts'].items():
            if 'frames_com_outside_support' not in d:
                print('   %-11s fell at %s' % (n, d['fell_at_s'])); continue
            print('   %-11s %5s %6s %6s %6s %4d/%-3d %7s %7.3f %5.2f %5.1f %5.1f %5s %7.2f' % (
                n, d['fell_at_s'] if d['fell_at_s'] is not None else '-', d['speed_forward_steady_m_s'], d['speed_over_command'], d['yaw_over_command'],
                d['frames_com_outside_support'], d['frames'], d['slip_loaded_mean_mm_s'], max(d['slip_loaded_m_per_foot'].values()) if d['slip_loaded_m_per_foot'] else float('nan'),
                d['peak_torque_share'], max(abs(x) for x in d['roll_deg']), max(abs(x) for x in d['pitch_deg']), d['frames_soles_overlap'], max(d['joint_at_stop_share'].values())))


if __name__ == '__main__':
    main()
