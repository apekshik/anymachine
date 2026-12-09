# RL training on fal (`anymachine-rl-train`)

Runs `train.py` on fal Serverless GPUs, one run per GPU, the same way the Blender farm runs render chunks.
Deployed on 2026-12-07 as **`<your-fal-account>/anymachine-rl-train`** (private, RTX 5090, at most 4 GPUs at once, scales to zero).

## How it works

1. `client.py` zips the trainer (`train.py`, `rlpilot/`) and the robot's folder (`model/`), uploads both to fal
   storage once, and submits one queue request per job with the config YAML as text, the `--set` list, the seed, the
   time budget and, if given, a policy to resume from.
2. fal starts a runner per request, up to the app's `max_concurrency`. The runner downloads the two zips (kept on its
   local disk by hash for later requests), runs `python train.py ...` and prints train.py's lines as they come.
3. The client polls the queue every 10 s and prints each job's latest line.
4. When train.py ends, the runner uploads `policy.pt`, `log.csv`, `config.yaml`, `result.json`, a zip of the rollouts,
   the mp4 previews and the full `train.log` to fal storage and returns their URLs. A failed run still returns its
   log and whatever files exist, with `ok: false`.
5. The client downloads everything into `runs/<name>/` in train.py's own layout, plus `job.json` (GPU, versions,
   timings, request id).

Rerunning the same client command skips finished runs and picks up requests that are still running. Ctrl-C only stops
the waiting; `--cancel` cancels.

## Commands

Deploy (run from `rl-pilot/`; used on 2026-12-07 with fal 1.84.1 on Python 3.13 from `fal_app/.venv`):

```
fal_app\.venv\Scripts\fal.exe deploy fal_app/app.py::RLTrain --app-name anymachine-rl-train --auth private
```

A redeploy keeps the scale settings of the previous deployment (keep-alive, concurrency caps) unless `--reset-scale`
is added. The deploying Python must be 3.13, the same as the image, because fal pickles the app.

Run jobs:

```
fal_app\.venv\Scripts\python.exe -u fal_app\client.py --app <your-fal-account>/anymachine-rl-train --name sweepA --seeds 1 2 3 --sweep rewards.weights.slip=-15,-25,-40 --set iterations=700 --out fal_app\runs
```

- Jobs are every combination of `--seeds` and each `--sweep key=v1,v2`, on top of `--set`. `--jobs FILE.json` takes
  an explicit list instead (one job per robot or per gait: `name`, `model`, `config`, `set`, `seed`, `minutes`, `resume`).
- `--minutes N`, `--resume policy.pt`, `--no-video` are train.py's own options.
- `--concurrency N` (default 4), `--pack K` (below), `--dry-run` (plan only, no key, no network),
  `--usd-per-hour 2.5` (prints a cost next to the GPU time).
- The key is read from the process environment only (`FAL_SERVERLESS_KEY`, then `FAL_KEY`) and must belong to the
  account that owns the app. Any Python 3.10+ runs the client; it uses the standard library only.

## Decisions

| Question | Choice | Why |
|---|---|---|
| Image | `python:3.13-slim` plus pinned pip wheels; no CUDA base image | torch 2.15.0 exists only as CUDA 13 builds (cu132, cu134) and carries its CUDA runtime; Warp carries its own. Only the host driver is needed (fal's 5090 hosts: 620.70.10). Python 3.13 because the fal CLI here runs 3.13. |
| Previews | `MUJOCO_GL=egl`, `libegl1`, `NVIDIA_DRIVER_CAPABILITIES=all` | Offscreen rendering worked on fal: all four mp4 previews came back in every test. |
| Trainer code | Sent with each request, not baked into the image | The trainer is still changing; no redeploy per change, and no build context (which breaks when deploying from Windows). |
| Machine | `GPU-RTX5090` | A run uses about 2 GB, so the cheapest fast single GPU wins. The pilot was timed on a 5090. |
| Long jobs | Queue only; `request_timeout = 7200` | 7200 s is fal's limit: the first deploy with 10800 was refused ("contact support to raise the limit"). The worker kills train.py at 6600 s. A full 1,500-iteration run took about 22 min of training at the measured rate. |
| Retries | Off: the client sends `X-Fal-No-Retry: 1`; the app sets `skip_retry_conditions = ["timeout"]` | fal otherwise restarts a request from zero, up to 10 attempts, when a runner dies or times out, and bills each. `--retry` turns them on. |
| Warm runner | None: `min_concurrency = 0`, `keep_alive = 60` | A cold start was about 45 to 55 s against jobs of many minutes. Idle keep-alive is billed. |
| Warp kernel cache | `WARP_CACHE_PATH` on local disk, seeded from `/data/rl-train/warp-cache/<GPU and driver>/` at start, saved back after a job | First job ever: about 80 s compiling 40 kernels, then about 110 s saving 128 files to `/data`. After that a new runner loaded all 40 from the cache and reached its first iteration in about 10 s. |

## Several variants on one GPU (`/pack`)

`--pack K` sends K jobs of the same robot in one request to the `/pack` endpoint; the runner starts the first, waits
for its kernels, then runs the rest beside it as separate processes. Memory is not the limit (about 2 GB each on a
32 GB card). Compute is: the processes share the GPU, so each variant's wall time grows, and the request must still
finish inside 2 hours. It pays only if K runs side by side take less than K times one run; that ratio has not been
measured (`checks/bench_parallel.py` is the tool for it). The endpoint was deployed but **not exercised on fal**, and
not locally either.

## Cost

- fal's public price list (https://fal.ai/pricing, read 2026-12-07) gives H100 $4.50/h and RTX PRO 6000 $4.00/h,
  billed per second, and **does not list the RTX 5090**. The Blender farm app's notes say $2.50/h for it; I could not
  confirm that figure from a fal page. Check the billing dashboard after these tests.
- Billed: runner setup, the request, and idle keep-alive. Not billed: waiting for hardware and pulling the image
  (https://fal.ai/docs/documentation/serverless/pricing).
- Measured on fal: 0.88 s per iteration with 4,096 worlds, plus about 1.5 min per job for start, rollouts and
  returning files.

| Job | GPU time | At $2.50/h (unconfirmed) | At $4.00/h |
|---|---|---|---|
| 700 iterations | about 12 min | $0.50 | $0.80 |
| 1,500 iterations (the config's default) | about 24 min | $1.00 | $1.60 |
| 10-job sweep of 1,500 iterations | about 4 GPU-hours | $10 | $16 |

The task brief's 26 to 63 minutes per job were measured on the local PC while it was busy with other work; at those
durations a job is $1.10 to $2.60 at $2.50/h.

## Tested

- **On fal, 2026-12-07**: one job (`--seeds 1 --minutes 3`) and a 2-job sweep (`--seeds 2 3 --minutes 3`) with
  `model/ringcrab.xml` and `configs/ringcrab_earth.yaml` unchanged. All three returned policy, log, config, result
  JSON, 4 rollout files plus summary, and 4 EGL-rendered previews. The sweep ran on two runners at once.
  Speed: 2.56 million physics steps per second with 4,096 worlds (pilot README: 3.6 million with 2,048 worlds on the
  local 5090; the local 4,096-world benchmark in `runs/_bench` shows 1.10 million with the GPU shared).
  Image build about 200 s; a deploy with the image cached 99 s. Requests used 14.7 GPU-minutes; with runner setup and
  idle keep-alive roughly 19, about $0.80 at $2.50/h. One deploy failed (the timeout limit); no container build failed.
- **Locally**: `tests/fake_fal.py` stands in for fal's queue and storage on 127.0.0.1 and runs the same job code on
  the local GPU; a tiny job went through `client.py` end to end. `uv pip compile` resolved the full pinned set for
  Linux x86_64, Python 3.13, wheels only (127 packages).
- **train.py needed no change for Linux.** It has no Windows-only paths, no multiprocessing and no fixed GL backend.
  One thing to know: it opens the config with the platform's default text encoding, so keep configs ASCII or UTF-8.

## Not tested

- `/pack`, `--resume`, `--jobs`, `--cancel`, picking up a running request after a restart, and uploads over 90 MB
  (multipart) on real fal.
- A job longer than 5 minutes; a failing job on fal; runner preemption.
- Any GPU other than the RTX 5090, and Python 3.13 with this trainer anywhere but on fal.
- How long fal keeps returned files. The client downloads them straight away.

## Open decisions

- **Key for running jobs**: the tests used the deploy key for the client too. A call-only key of the same account
  would be the safer one to use day to day.
- **Concurrency cap**: 4 now (`max_concurrency` in `app.py`; redeploy with `--reset-scale`, or `fal apps scale`).
- **GPU**: RTX 5090 now; its price needs confirming on the dashboard.
- **The app runs whatever code a caller sends**, so it must stay private.

## Files

| Path | What |
|---|---|
| `app.py` | the fal app: image, scaling, the two endpoints, the job code |
| `client.py` | sweeps: bundle, upload, submit, poll, download |
| `tests/fake_fal.py` | local stand-in for fal, for testing without a key |
| `runs/`, `runs_smoke.log`, `runs_sweep.log` | results and client output of the fal tests |
| `.venv/` | Python 3.13 with fal 1.84.1 (the CLI used to deploy) |
