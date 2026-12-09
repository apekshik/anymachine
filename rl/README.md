# RL walking pilot: ring-antenna crab

Train a four-legged machine to walk in a physics simulator (Earth gravity, 9.81 m/s2), bake the learned motion back
onto its Blender rig, and measure it against the hand-made animation. Source robot (read only):
`D:\Developer\anymachine\.claude\worktrees\robot-ringcrab\ringcrab\`, commit `cf445e3`; copies of what was used are in `src/`.

## Choices

- **Simulator: MuJoCo 4.1.0 stepped on the GPU by MuJoCo Warp 4.1.0** (`mujoco-warp`, Warp 1.20), PPO in PyTorch 2.15
  (own small implementation, `rlpilot/ppo.py`). Checked on the day: both install from PyPI as plain wheels and run
  natively on Windows and Linux; no Isaac install. Measured here: 3.6 million physics steps per second with 2,048
  worlds of this model. CPU stepping was ruled out because the CPU was 97 % busy with other work.
- **Footprint**: `.venv` 3.6 GB (PyTorch with CUDA is most of it). Python 3.12 managed by `uv`; nothing system-wide.
- **Timing**: physics 480 Hz, policy 48 Hz, recording 24 fps. 4,096 worlds, 48 steps per iteration.

## Commands (same on Linux)

```
python export/make_mjcf.py                                   # model/ringcrab.xml from src/*.json + model/ringcrab_bodies.json
python export/check_model.py                                 # stand test, joint-direction sheet
python train.py --model model/ringcrab.xml --config configs/ringcrab_earth.yaml --out runs/NAME [--set a.b=value] [--minutes N] [--resume policy.pt]
blender -b bake/ringcrab_rl.blend --python bake/bake_rollouts.py -- runs/NAME/rollouts runs/NAME/metrics.json
blender -b bake/ringcrab_rl.blend --python bake/render_previews.py -- runs/NAME/metrics.json previews/frames
```

`model/ringcrab_bodies.json` (inertia tensors and bone tree) comes from Blender once:
`blender -b <copy of robot>.blend --python export/blender_dump_bodies.py -- model/ringcrab_bodies.json`.

The final policy was trained in stages (each is the one command above):

1. `--set iterations=700` from scratch (run r5, 26.3 min).
2. Fine-tunes, each `--resume` the one before with
   `--set rewards.weights.com_margin=-10 --set rewards.weights.slip=-25 --set rewards.weights.track_yaw=4 --set ppo.min_log_std=-2.6 --set ppo.entropy=0.001 --set ppo.lr=0.0001`
   (r6, 9.8 min), then the same plus `rewards.weights.slip_lin=-6` on the stiffer friction model (r7, 10.5 min),
   then `slip_lin=-20` (r8, 16.1 min).

## Layout

| Path | What |
|---|---|
| `export/` | Blender dump of mass and inertia per bone, MJCF generator, model check |
| `model/ringcrab.xml` | the simulated robot; `ringcrab_model_info.json` has the check numbers and actuator sizes |
| `rlpilot/` | environment (`env.py`), PPO (`ppo.py`), rollout recorder (`rollout.py`) |
| `configs/ringcrab_earth.yaml` | gravity, gait, commands, rewards, randomisation, seeds, rollouts |
| `runs/final/` | `policy.pt`, `rollouts/*.npz`, `metrics.json`, training logs |
| `bake/` | bake and preview scripts, `ringcrab_rl.blend` (copy of the robot with `A_RL_*` actions) |
| `previews/` | preview clips and the side-by-side |

## Second pass: foot lock, running gaits, parallel runs, previews

### Foot lock in the bake

`bake/bake_rollouts.py <rollouts dir> <metrics json> [--prefix Trot_] [--no-hand] [--no-lock]` now runs a foot-lock
pass before keying: stance comes from the simulator's contact force (more than 2 % of the weight, replayed on the CPU
by `rlpilot/rollout.py`); a planted foot is pinned at its mean simulated position at pad height, the pad kept flat and
its heading held; the leg is solved to the pin (bounded, double precision, analytic Jacobian); pins blend in and out
over 5 frames. A contact that moves more than 6 mm per frame is treated as a skid: it is shown sliding at ground
height and is not pinned. The preview ground sits 4 mm under the soles so nothing is coplanar.
Numbers per clip are in `runs/final_v2/metrics.json` (`rl_raw` before, `rl` after, `lock` what the pass did).

### Running gaits

```
python train.py --model model/ringcrab.xml --config configs/ringcrab_trot.yaml  --out runs/NAME [--resume policy.pt] [--minutes N]
python train.py --model model/ringcrab.xml --config configs/ringcrab_bound.yaml --out runs/NAME [--resume policy.pt] [--minutes N]
python train.py ... --rollouts-only --resume runs/final_trot/policy.pt --out runs/final_trot      # accel, stop, turn clips
python checks/eval_sweep.py runs/NAME --speeds 1 2 3 4                                            # physical numbers per speed
```

- Motors for running: thigh 88.8, shin 39.1, lower 44.9 kN m (8 x the worst standing torque, about 2.5 x the weight
  on one leg), hip yaw 28 kN m (0.75 x the weight sideways at the foot). Joint targets move at most 4 rad/s.
- Timing: the policy sets its own gait clock rate (0.75 to 1.35 x of a 0.95 s base period), the clock keeps running
  while the hull is still moving, and the phase offsets set the gait (diagonal pairs = trot, front pair then rear pair = bound).
- New reward terms (all off unless a config names them): `track_prog`, `joint_speed`, `pose_all`, `grf_over`, `ankle_low`.
- Stages, 16,384 worlds each, two runs side by side (140 min of wall time in total, including 12 min of aborted starts):
  A `configs/ringcrab_run.yaml` from scratch with a speed curriculum (23 min: fast but twitchy, 0.5 s strides);
  B slower clock and strong stance, slip and impact penalties (55 min: the bound kept, the trot collapsed to a shuffle);
  C the two config files above, trot restarted from A, bound continued from B (18 + 12 min);
  D trot only, 20 min with `gait.active_speed=0.8`, `commands.stand=0.25`, `stand_still=-8`, `pose=-2` so it stops.
  The same stage D made the bound worse and was dropped for it; the bound config holds the stage C values.
- Final policies: `runs/final_trot/policy.pt`, `runs/final_bound/policy.pt`; numbers in `rollouts/summary.json` and
  `checks/run_slip.json`.

### Several runs on one GPU

`python checks/bench_parallel.py --out checks/bench_parallel_c.json` (crawl config, 48 steps per iteration; RTX 5090,
desktop apps only on the card: about 4 GB, GPU otherwise idle).

| Case | s per iteration | physics steps/s total | samples/s total | GPU memory added | GPU busy |
|---|---|---|---|---|---|
| 1 process, 4,096 worlds | 1.20 | 1.78 M | 163 k | 1.9 GB | 50 % |
| 2 processes | 1.86 each | 2.29 M | 211 k | 3.7 GB | 89 % |
| 3 processes | 2.84 each | 2.26 M | 208 k | 5.6 GB | 89 % |
| 4 processes | 3.70 each | 2.29 M | 212 k | 7.5 GB | 90 % |
| 1 process, 8,192 worlds | 1.43 | 3.05 M | 275 k | 2.8 GB | 57 % |
| 1 process, 16,384 worlds | 1.93 | 4.67 M | 407 k | 4.5 GB | 67 % |

Two processes give 1.29 x the throughput of one; a third and fourth add nothing. One process with 16,384 worlds gives
2.6 x. With other people's renders on the card (`checks/bench_parallel.json`, `bench_parallel_b.json`) every process
slows to the same crawl whatever its world count, so large world counts are also the safer choice then.

### Previews

```
blender -b bake/ringcrab_rl.blend --python bake/render_previews.py -- bake/jobs_crawl.json previews/frames_v2 [job ...] [--still N,N]
python bake/make_run_jobs.py trot runs/final_trot/rollouts bake/jobs_trot.json
```

EEVEE, 1280x720, 24 fps, every frame, motion blur, sun with soft shadows, plain concrete pad, 1.75 m mannequins built
by the script. Clips are in `previews/v2/`, frames in `previews/frames_v2/`. `bake/render_previews_v1.py` is the old script.

Results of the second pass (details in the files named above): trot 3.4 m/s (Froude 1.06), bound 4.8 m/s (Froude 2.14),
both with a flight phase; feet skid while loaded (0.6 and 1.2 m/s on average) and peak ground force is 4.4 to 5.6 x the
weight, so neither reads as a careful heavy machine yet. The trot stops and stands; the bound never comes to rest.
