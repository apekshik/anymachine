"""Write multi/configs/<robot>_earth.yaml for the five walkers from multi/model/<robot>/<robot>_model_info.json.

    python multi/make_configs.py

One layout for two and four legs; the per-robot numbers are in ROBOTS below. Lengths scale with hip height, pushes
with mass (push_dv, m/s). Torque limits are the model's own (stated in each config's header); joint speed limits are
stated in env.max_joint_speed.
"""
import json, math, os
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))

ROBOTS = dict(
    #            period  lean [roll, pitch] deg   yaw cmd   joint speed  notes
    redstar=dict(period=3.0, lean=[3.0, 2.0], wz=0.08, wmax=1.5),
    snowwalker=dict(period=4.0, lean=[3.0, 2.0], wz=0.0, wmax=1.5),
    gunwalker=dict(period=3.5, lean=[6.0, 2.0], wz=0.0, wmax=1.5),
    twincab=dict(period=3.2, lean=[11.0, 3.0], wz=0.0, wmax=1.5),
    pipebot=dict(period=8.0, lean=[2.0, 2.0], wz=0.06, wmax=1.0),
)


def make(robot):
    info = json.load(open(os.path.join(HERE, 'model', robot, robot + '_model_info.json')))
    P = ROBOTS[robot]
    H, L, M, low = info['hull_z'], info['hip_z'], info['total_kg'], info['lowest_body_z']
    feet = sorted(set(a.split('.')[1] for a in info['actuators']))
    nf = len(feet); biped = nf == 2
    v = round((0.10 if biped else 0.05) * math.sqrt(9.81 * L), 2)
    wz = P['wz']
    if biped:
        offs = {'L': 0.0, 'R': 0.5}; swing = 0.30
    else:
        offs = {'FR': 0.0, 'RR': 0.25, 'FL': 0.5, 'RL': 0.75}; swing = 0.15
    cfg = dict(
        seed=1, num_envs=4096, iterations=1200,
        env=dict(gravity=9.81, actuator_scale=1.0, substeps=10, episode_seconds=20, action_scale=0.4, target_filter=0.7,
                 contact_tol=round(0.012 * max(1.0, L / 1.4), 3), pad_radius=0.0, max_tilt_deg=30 if biped else 35,
                 min_hull_z=round(0.6 * H, 2), min_body_z=round(0.45 * low, 2), stance_shift=[0.0, 0.0, 0.0],
                 nconmax=8 * nf + 16, njmax=4 * (8 * nf + 16), max_joint_speed=P['wmax']),
        gait=dict(period=P['period'], swing_fraction=swing, clearance=round(0.06 * L, 2), phase_offsets=offs,
                  heel_fraction=0.04, toe_fraction=0.04, shift_lead=0.10 if biped else 0.04),
        commands=dict(vx=v, vx_range=[round(-0.5 * v, 2), v], vy=0.0, wz=wz, deadband=round(0.2 * v, 3) if wz == 0 else min(round(0.2 * v, 3), 0.5 * wz),
                      stand=0.15, single_axis=0.45, resample=[6.0, 12.0], track_tau=2.0),
        randomise=dict(friction=[0.6, 1.1], joint_noise=0.03 if biped else 0.05, push_interval=[6.0, 14.0], push_dv=0.35, push_seconds=0.2),
        rewards=dict(track_sigma=[round(max(0.08, 0.5 * v), 3), 0.08], slip_clip=0.1, margin_target=0.10, height_offset=0.0,
                     lean_free_deg=P['lean'], shift_point='zmp' if biped else 'com', shift_target=0.05, shift_cap=0.4, xcom_gain=0.0, cop_target=0.03, cop_cap=0.4, swing_flat_share=0.3,
                     weights=dict(track_lin=4.0, track_yaw=2.0, track_now=0.5, upright=-5.0, height=-20.0, hull_vz=-1.0, hull_wxy=-0.5, hull_acc=-0.01,
                                  action_rate=-0.3, action_acc=-0.1, joint_vel=-0.01, joint_acc=-0.00002, torque=-0.05, joint_limit=-20.0, joint_speed=-1.0,
                                  slip=-15.0, slip_lin=-4.0, swing_contact=-2.0, stance=1.5, swing=4.0, unsched_air=-1.5, touchdown=-2.0,
                                  com_margin=0.0 if biped else -5.0, shift_margin=-6.0 if biped else -5.0, cop_margin=-2.0,
                                  feet_flat=-6.0, edge_contact=-1.5, toe_stub=-2.0, pose=-1.0, stand_still=-5.0, fall=-30.0)),
        ppo=dict(steps_per_iter=48, epochs=5, minibatches=4, gamma=0.995, lam=0.95, clip=0.2, lr=0.0003, target_kl=0.01, entropy=0.004,
                 min_log_std=-1.9, value_coef=1.0, hidden=[256, 256, 128], init_std=0.3 if biped else 0.4),
    )
    ro = dict(
        forward=dict(seconds=10, cmd=[v, 0.0, 0.0], lead=dict(seconds=5, cmd=[v, 0.0, 0.0])),
        walk20=dict(seconds=20, cmd=[v, 0.0, 0.0]),
        start_stop=dict(seconds=10, schedule=[[0.0, [0.0, 0.0, 0.0]], [1.5, [v, 0.0, 0.0]], [7.0, [0.0, 0.0, 0.0]]]),
        shove=dict(seconds=8, cmd=[0.0, 0.0, 0.0], push=dict(at=2.0, dv=[0.0, 0.4, 0.0], seconds=0.2)),
        shove_walk=dict(seconds=8, cmd=[v, 0.0, 0.0], lead=dict(seconds=5, cmd=[v, 0.0, 0.0]), push=dict(at=3.0, dv=[0.0, 0.3, 0.0], seconds=0.2)),
    )
    if wz > 0:
        ro['turn'] = dict(seconds=8, cmd=[0.0, 0.0, wz], lead=dict(seconds=4, cmd=[0.0, 0.0, wz]))
        ro['walk_turn'] = dict(seconds=8, cmd=[round(0.7 * v, 2), 0.0, wz], lead=dict(seconds=4, cmd=[round(0.7 * v, 2), 0.0, wz]))
    cfg['rollouts'] = ro
    head = ['# %s, Earth gravity, commit %s. Written by multi/make_configs.py from multi/model/%s/%s_model_info.json.' % (robot, info['commit'], robot, robot),
            '# %.0f kg, hip height %.2f m, %d legs, sole %.2f x %.2f m. Commands: forward/back%s; no sideways.' % (M, L, nf, info['sole_size'][0], info['sole_size'][1], ' and yaw' if wz > 0 else ' only (no yaw demanded)'),
            '# Torque limits (model file, N m): ' + ', '.join('%s %.0f' % (k, t) for k, t in info['torque_limit'].items()),
            '# Joint speed limit: env.max_joint_speed rad/s on the joint targets; rewards.weights.joint_speed penalises faster joints.',
            '# Pushes: randomise.push_dv is the hull speed change in m/s (impulse = dv x mass = %.0f N s at the top of the range).' % (0.35 * M)]
    os.makedirs(os.path.join(HERE, 'configs'), exist_ok=True)
    path = os.path.join(HERE, 'configs', robot + '_earth.yaml')
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(head) + '\n' + yaml.safe_dump(cfg, sort_keys=False, default_flow_style=None, width=160))
    print(path, 'v', v, 'period', P['period'])


if __name__ == '__main__':
    for r in ROBOTS:
        make(r)
