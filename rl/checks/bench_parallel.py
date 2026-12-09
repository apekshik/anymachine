"""Measure training throughput on one GPU: k processes side by side, or one process with more worlds.

    python checks/bench_parallel.py --out checks/bench_parallel.json [--procs 1 2 3 4] [--worlds 4096 8192 16384]
                                    [--config configs/ringcrab_earth.yaml] [--iters 24] [--mem-cap-mib 16000]

Each case runs train.py --bench (no rollouts) and samples nvidia-smi once a second. A case is skipped when the memory
it is expected to need (from the cases before it) would pass the cap. Never touches other processes.
"""
import argparse, json, os, subprocess, sys, time, threading

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
ap = argparse.ArgumentParser()
ap.add_argument('--out', required=True); ap.add_argument('--config', default='configs/ringcrab_earth.yaml'); ap.add_argument('--model', default='model/ringcrab.xml')
ap.add_argument('--procs', type=int, nargs='*', default=[1, 2, 3, 4]); ap.add_argument('--worlds', type=int, nargs='*', default=[4096, 8192, 16384])
ap.add_argument('--base-worlds', type=int, default=4096); ap.add_argument('--iters', type=int, default=24); ap.add_argument('--mem-cap-mib', type=float, default=16000)
ap.add_argument('--set', action='append', default=[])
a = ap.parse_args()
TMP = os.path.join(ROOT, 'runs', '_bench'); os.makedirs(TMP, exist_ok=True)


def smi(q):
    return subprocess.run(['nvidia-smi', '--query-gpu=' + q, '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout.strip()


def cpu_busy():
    try:
        o = subprocess.run(['typeperf', r'\Processor(_Total)\% Processor Time', '-sc', '3'], capture_output=True, text=True, timeout=20).stdout
        v = [float(l.split(',')[1].strip('"')) for l in o.splitlines() if l.startswith('"') and 'Processor' not in l]
        return round(sum(v) / len(v), 1)
    except Exception:
        try:
            return round(os.getloadavg()[0] / os.cpu_count() * 100, 1)
        except Exception:
            return None


def proc_mem():
    """GPU memory per process id, MiB. Windows (WDDM hides it from nvidia-smi): the GPU Process Memory counter."""
    out = {}
    if os.name == 'nt':
        import csv, io
        o = subprocess.run(['typeperf', r'\GPU Process Memory(*)\Dedicated Usage', '-sc', '1'], capture_output=True, text=True, errors='ignore').stdout
        rows = [r for r in csv.reader(io.StringIO(o)) if len(r) > 3]
        if len(rows) >= 2:
            for h, v in zip(rows[0][1:], rows[1][1:]):
                try:
                    pid = int(h.split('pid_')[1].split('_')[0]); out[pid] = out.get(pid, 0.0) + float(v) / 2 ** 20
                except Exception:
                    pass
    else:
        o = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout
        for l in o.strip().splitlines():
            try:
                pid, mm = l.split(','); out[int(pid)] = float(mm)
            except Exception:
                pass
    return out


def proc_names(pids):
    if os.name != 'nt':
        return {}
    o = subprocess.run(['tasklist', '/fo', 'csv', '/nh'], capture_output=True, text=True, errors='ignore').stdout
    names = {}
    for l in o.splitlines():
        f = l.strip('"').split('","')
        if len(f) > 1 and f[1].isdigit() and int(f[1]) in pids:
            names[int(f[1])] = f[0]
    return names


def case(k, worlds):
    base_mem = float(smi('memory.used')); base_cpu = cpu_busy()
    apps = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,name,used_memory', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip().splitlines()
    procs = []
    samples = []; stop = [False]; pm = []
    pm0 = proc_mem()
    big = {p: v for p, v in pm0.items() if 500 < v < 40000}
    nm = proc_names(set(big))
    others = ['%s (pid %d): %.0f MiB' % (nm.get(p, '?'), p, v) for p, v in sorted(big.items(), key=lambda x: -x[1])]

    def watch():
        while not stop[0]:
            try:
                m, u = smi('memory.used,utilization.gpu').split(',')
                samples.append((time.time(), float(m), float(u)))
                pids = [int(open(o + '.json.pid').read()) for _, o in procs if os.path.exists(o + '.json.pid')]
                if pids:
                    x = proc_mem(); pm.append([x.get(p, 0.0) for p in pids])
            except Exception:
                pass
            time.sleep(0.5)
    th = threading.Thread(target=watch, daemon=True); th.start()
    t0 = time.time()
    for i in range(k):
        out = os.path.join(TMP, 'k%d_w%d_%d' % (k, worlds, i))
        cmd = [sys.executable, os.path.join(ROOT, 'train.py'), '--model', a.model, '--config', a.config, '--out', out, '--no-video', '--bench', out + '.json',
               '--set', 'num_envs=%d' % worlds, '--set', 'iterations=%d' % a.iters, '--set', 'seed=%d' % (i + 1)] + [x for s in a.set for x in ('--set', s)]
        procs.append((subprocess.Popen(cmd, cwd=ROOT, stdout=open(out + '.log', 'w'), stderr=subprocess.STDOUT), out))
    for p, _ in procs:
        p.wait()
    wall = time.time() - t0
    stop[0] = True; th.join()
    res = [json.load(open(o + '.json')) for p, o in procs if os.path.exists(o + '.json')]
    if len(res) < k:
        return dict(procs=k, worlds=worlds, failed=True, log=open(procs[0][1] + '.log').read()[-1500:])
    mid = [s for s in samples if t0 + 0.45 * wall < s[0] < t0 + 0.95 * wall] or samples
    mean = lambda v: sum(v) / len(v)
    it = mean([r['iter_s'] for r in res])
    return dict(procs=k, worlds=worlds, iter_s=round(it, 3), collect_s=round(mean([r['collect_s'] for r in res]), 3), update_s=round(mean([r['update_s'] for r in res]), 3),
                physics_steps_per_s_each=round(mean([r['physics_steps_per_s'] for r in res])), physics_steps_per_s_total=round(sum(r['physics_steps_per_s'] for r in res)),
                samples_per_s_each=round(mean([r['samples_per_s'] for r in res])), samples_per_s_total=round(sum(r['samples_per_s'] for r in res)),
                gpu_mem_mib_before=base_mem, gpu_mem_mib_peak=max(s[1] for s in samples), gpu_mem_mib_added=round(sum(max(x[i] for x in pm if len(x) > i) for i in range(k))),
                gpu_mem_mib_each=round(sum(max(x[i] for x in pm if len(x) > i) for i in range(k)) / k), other_heavy_gpu_processes=others,
                gpu_util_pct=round(mean([s[2] for s in mid]), 1), torch_mem_gb_each=round(mean([r['torch_mem_gb'] for r in res]), 2),
                cpu_busy_pct_before=base_cpu, wall_s=round(wall, 1))


OUT = dict(config=a.config, iters=a.iters, gpu=smi('name'), started=time.strftime('%Y-%m-%d %H:%M:%S'), cases=[])
per_proc = None; per_world = None
todo = [(k, a.base_worlds) for k in a.procs] + [(1, w) for w in a.worlds if w != a.base_worlds or 1 not in a.procs]
for k, w in todo:
    now = float(smi('memory.used'))
    need = (per_proc * k if (per_proc and w == a.base_worlds) else 0) or (per_world * w if per_world else 0)
    if now + need > a.mem_cap_mib:
        OUT['cases'].append(dict(procs=k, worlds=w, skipped='would need about %.0f MiB on top of %.0f MiB in use: over the %.0f MiB cap' % (need, now, a.mem_cap_mib)))
        print(OUT['cases'][-1], flush=True); continue
    r = case(k, w); OUT['cases'].append(r); print(json.dumps(r), flush=True)
    if not r.get('failed'):
        if w == a.base_worlds:
            per_proc = r['gpu_mem_mib_added'] / k
        if k == 1:
            per_world = max(per_world or 0, r['gpu_mem_mib_added'] / w) if w > a.base_worlds else (per_world or r['gpu_mem_mib_added'] / w)
    json.dump(OUT, open(a.out, 'w'), indent=1)
    time.sleep(3)
json.dump(OUT, open(a.out, 'w'), indent=1)
