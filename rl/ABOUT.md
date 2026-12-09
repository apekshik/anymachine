# Learned walks for the AnyMachine robots

Six AnyMachine robots (ring crab, snow walker, gun walker, twin cab, pipe robot, red star) taught to walk by
reinforcement learning in simulation, then baked back onto their Blender rigs.

- **Method:** MuJoCo stepped on the GPU by MuJoCo Warp, with a small PPO implementation in PyTorch. Earth gravity only.
- **Ring crab pilot:** this folder. `README.md` has the commands, choices and results (crawl, trot and bound).
- **Five more robots:** `multi/`, trained as parallel jobs on fal Serverless GPUs with the app in `fal_app/`.
- **Clip:** `media/lineup_six_forward.mp4` shows all six walking.

## What is here and what is not

| Here | Not here |
|---|---|
| Trainer, environment, PPO, rollout recorder (`train.py`, `rlpilot/`) | The robots' `.blend` files and GLBs (this repository ignores them) |
| Simulated robot models (`model/`, `multi/model/`) and the exporters that made them | Recorded rollouts and intermediate training runs |
| Configs and the final policy for each robot (`runs/*/policy.pt`, `multi/runs/*/final/`) | The baked `.blend` files and most preview videos |
| Bake and preview scripts, check sheets | The Python environment (see `requirements.txt`) |

The bake scripts need each robot's Blender file. Paths in the notes and JSON that start with `D:\Developer` are from
the machine this was built on.

## Known limits

- Every robot walks without falling, but several lean on design limits of the models: hip travel on the gun walker,
  undersized ankle motors on the snow walker, a waddle from the twin cab's wide track.
- The ring crab's trot and bound skid, and its bound does not stop cleanly.
- The fal app runs whatever code the caller sends it, so deploy it with private auth only.
