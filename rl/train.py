"""Train a velocity-command walking policy. One headless command, same on Windows and Linux:

    python train.py --model model/ringcrab.xml --config configs/ringcrab_earth.yaml --out runs/NAME
                    [--set key.sub=value ...] [--minutes 60] [--resume runs/OTHER/policy.pt] [--no-video]
                    [--bench FILE.json]   (timing only: no rollouts; writes steps per second and seconds per iteration)

In:  the robot model (MJCF) and a config (YAML). Out, in --out: policy.pt (weights, observation normaliser, config),
     log.csv, config.yaml (as run), rollouts/*.npz (+ summary.json, sim_*.mp4 if a GL context exists), result.json.
"""
import argparse, os, sys, time, json, csv
import yaml, torch, numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rlpilot.env import WalkerEnv
from rlpilot.ppo import ActorCritic, PPO
from rlpilot import rollout


def set_key(cfg, dotted, value):
    ks = dotted.split('.'); d = cfg
    for k in ks[:-1]:
        d = d.setdefault(k, {})
    d[ks[-1]] = yaml.safe_load(value)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True); ap.add_argument('--config', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--set', action='append', default=[]); ap.add_argument('--minutes', type=float, default=0)
    ap.add_argument('--resume'); ap.add_argument('--no-video', action='store_true'); ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--rollouts-only', action='store_true'); ap.add_argument('--bench')
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    for s in a.set:
        k, v = s.split('=', 1); set_key(cfg, k, v)
    os.makedirs(a.out, exist_ok=True)
    if a.bench:
        open(a.bench + '.pid', 'w').write(str(os.getpid()))
    yaml.safe_dump(cfg, open(os.path.join(a.out, 'config.yaml'), 'w'), sort_keys=False)
    torch.manual_seed(cfg['seed']); np.random.seed(cfg['seed'])
    dev = a.device
    env = WalkerEnv(a.model, cfg, 4 if a.rollouts_only else cfg['num_envs'], device=dev, seed=cfg['seed'])
    p = cfg['ppo']
    ac = ActorCritic(env.num_obs, env.num_act, tuple(p['hidden']), p['init_std']).to(dev)
    if a.resume:
        ck = torch.load(a.resume, map_location=dev)
        ac.load_state_dict(ck['model'])
        if cfg['commands'].get('curriculum') and 'cmd_scale' in ck:
            env.cmd_scale = max(env.cmd_scale, float(ck['cmd_scale']))
    algo = PPO(ac, p, dev)
    T, N = p['steps_per_iter'], env.N
    t0 = time.time()
    if not a.rollouts_only:
        obs = env.obs()
        logf = open(os.path.join(a.out, 'log.csv'), 'w', newline=''); writer = None
        ep_ret = torch.zeros(N, device=dev); ep_len = torch.zeros(N, device=dev)
        ep_stat = [0.0, 0.0, 0.0]                                   # running mean of finished episodes: return, length, weight
        times = []
        sync = lambda: torch.cuda.synchronize() if str(dev).startswith('cuda') else None
        for it in range(cfg['iterations']):
            sync(); ta = time.time()
            buf = dict(obs=torch.zeros(T, N, env.num_obs, device=dev), act=torch.zeros(T, N, env.num_act, device=dev), logp=torch.zeros(T, N, device=dev),
                       rew=torch.zeros(T, N, device=dev), done=torch.zeros(T, N, device=dev), val=torch.zeros(T, N, device=dev), tout=torch.zeros(T, N, device=dev))
            terms, stats = {}, dict(out_frac=0.0, fall_rate=0.0, slip_speed=0.0, nan=0, cmd_scale=0.0, speed=0.0, speed_top=0.0)
            acc_ret = torch.zeros((), device=dev); acc_len = torch.zeros((), device=dev); acc_n = torch.zeros((), device=dev)
            with torch.no_grad():
                for t in range(T):
                    ac.norm.update(obs)
                    dist = ac.dist(obs); act = dist.sample()
                    buf['obs'][t] = obs; buf['act'][t] = act; buf['logp'][t] = dist.log_prob(act).sum(-1); buf['val'][t] = ac.value(obs)
                    obs, rew, done, ex = env.step(act)
                    buf['rew'][t] = rew; buf['done'][t] = done.float(); buf['tout'][t] = ex['time_outs'].float()
                    ep_ret += rew; ep_len += 1
                    dn = done.float()                                # no read-back inside the loop
                    acc_ret = acc_ret + (ep_ret * dn).sum(); acc_len = acc_len + (ep_len * dn).sum(); acc_n = acc_n + dn.sum()
                    ep_ret = ep_ret * (1 - dn); ep_len = ep_len * (1 - dn)
                    for k, v in ex['terms'].items(): terms[k] = terms.get(k, 0.0) + v / T
                    for k in stats: stats[k] = stats[k] + ex['stats'][k] / (1 if k == 'nan' else T)
                last_v = ac.value(obs)
            keys_t, keys_s = list(terms), list(stats)                 # one read-back for all the logged numbers
            vals = torch.stack([torch.as_tensor(v, dtype=torch.float32, device=dev) for v in list(terms.values()) + list(stats.values())]).cpu().tolist()
            terms = dict(zip(keys_t, vals[:len(keys_t)])); stats = dict(zip(keys_s, vals[len(keys_t):]))
            sync(); tb = time.time()
            info = algo.update(buf, last_v)
            sync(); tc = time.time(); times.append((tb - ta, tc - tb))
            kn = float(acc_n)
            if kn > 0:                                               # exponential mean over finished episodes (about the last 4000)
                wgt = min(1.0, kn / 4000.0) if ep_stat[2] else 1.0
                ep_stat = [ep_stat[0] + wgt * (float(acc_ret) / kn - ep_stat[0]), ep_stat[1] + wgt * (float(acc_len) / kn - ep_stat[1]), 1.0]
            row = dict(iter=it, minutes=round((time.time() - t0) / 60, 2), reward_per_s=round(buf['rew'].mean().item() / env.dt, 3),
                       ep_len_s=round(ep_stat[1] * env.dt, 2), ep_ret=round(ep_stat[0], 2),
                       std=round(ac.log_std.exp().mean().item(), 3), lr=algo.lr, kl=round(info['kl'], 4), vloss=round(info['vloss'], 4),
                       com_outside_frac=round(stats['out_frac'], 4), falls_per_env_s=round(stats['fall_rate'], 5), slip_m_s=round(stats['slip_speed'], 4), nan=stats['nan'],
                       cmd_scale=round(stats['cmd_scale'], 3), speed=round(stats['speed'], 3), speed_top=round(stats['speed_top'], 3),
                       collect_s=round(tb - ta, 3), update_s=round(tc - tb, 3))
            row.update({'r_' + k: round(v, 4) for k, v in terms.items()})
            if writer is None:
                writer = csv.DictWriter(logf, fieldnames=list(row)); writer.writeheader()
            writer.writerow(row); logf.flush()
            if it % 25 == 0 or it == cfg['iterations'] - 1:
                print('it %4d  %.1f min  rew/s %.2f  ep %.1fs  track %.2f/%.2f  swing %.2f  stance %.2f  out %.3f  falls %.4f  slip %.3f  std %.2f  nan %d  air %.2f  scale %.2f  v %.2f  v95 %.2f  %.2f+%.2f s' % (
                    it, row['minutes'], row['reward_per_s'], row['ep_len_s'], terms['track_lin'], terms['track_yaw'], terms['swing'], terms['stance'],
                    row['com_outside_frac'], row['falls_per_env_s'], row['slip_m_s'], row['std'], row['nan'], terms['unsched_air'],
                    row['cmd_scale'], row['speed'], row['speed_top'], row['collect_s'], row['update_s']), flush=True)
            stop = bool(a.minutes) and (time.time() - t0) / 60 > a.minutes
            if it % 100 == 99 or it == cfg['iterations'] - 1 or stop:
                torch.save(dict(model=ac.state_dict(), cfg=cfg, num_obs=env.num_obs, num_act=env.num_act, iter=it, cmd_scale=env.cmd_scale), os.path.join(a.out, 'policy.pt'))
            if stop:
                print('time budget reached at iteration', it); break
        logf.close()
        if a.bench:
            tt = np.array(times[2:]) if len(times) > 4 else np.array(times)      # the first iterations include warm-up
            col, upd = float(np.median(tt[:, 0])), float(np.median(tt[:, 1]))
            json.dump(dict(num_envs=N, steps_per_iter=T, substeps=env.substeps, iterations=len(times), collect_s=col, update_s=upd, iter_s=col + upd,
                           physics_steps_per_s=N * T * env.substeps / col, physics_steps_per_s_incl_update=N * T * env.substeps / (col + upd),
                           samples_per_s=N * T / (col + upd), torch_mem_gb=torch.cuda.max_memory_allocated() / 1e9,
                           torch_reserved_gb=torch.cuda.memory_reserved() / 1e9, wall_s=time.time() - t0), open(a.bench, 'w'), indent=1)
            return
    train_min = (time.time() - t0) / 60
    del env
    summ = rollout.record(a.model, cfg, ac, os.path.join(a.out, 'rollouts'), device=dev, video=not a.no_video)
    json.dump(dict(train_minutes=round(train_min, 2), rollouts=summ), open(os.path.join(a.out, 'result.json'), 'w'), indent=1)
    print('TRAIN_MINUTES %.1f' % train_min)
    print(json.dumps(summ))


if __name__ == '__main__':
    main()
