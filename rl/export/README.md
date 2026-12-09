# Robot export: script-built Blender walkers to MuJoCo models

One exporter for every walker built on the AnyMachine rig pattern (a `*_rig.py` with `REST`, `PARENT`, `JOINT`,
`LIMITS`, `solve`). It writes a MuJoCo model in the ring crab pilot's conventions, so `train.py` takes it unchanged.
Nothing here trains anything. The three files that were already in this folder (`blender_dump_bodies.py`,
`make_mjcf.py`, `check_model.py`) are the ring crab pilot's own and are not used by this exporter.

## Commands

```
# 1. once per robot, in Blender, on a COPY of the robot (export/src/<robot>/: committed scripts + the built .blend)
blender -b export/src/<robot>/<robot>.blend --python export/blender_dump.py -- export/robots/<robot>.json export/dumps/<robot>_dump.json
# 2. plain Python (the pilot's .venv is enough: numpy, mujoco)
python export/export_robot.py <robot>     # model/<robot>/<robot>.xml, <robot>_model_info.json, configs/<robot>_earth.yaml
python export/check_robot.py <robot>      # model/<robot>/<robot>_checks.json, export/checks/<robot>_poses.png
python export/smoke_env.py <robot>        # the trainer's own environment, 8 worlds, zero actions, 6 s (small GPU job)
python export/summary.py                  # the check numbers of every exported robot
```

| File | What |
|---|---|
| `robots/<robot>.json` | the per-robot description: rig module, hull bone, leg chain, linkages, passive joints, foot body, the build's mass rule restated, reference mass, test poses |
| `blender_dump.py` | Blender side, general: rig tables, per-part volume and area moments, sole outlines, rig forward kinematics for the test poses, bone frames at frames of an action |
| `export_robot.py` | mass rule, bodies, joints, soles, actuator sizing, MJCF, model info, config |
| `check_robot.py` | mass, forward kinematics, 20 s stand, one-foot balance search, pictures |
| `smoke_env.py` | builds `rlpilot.env.WalkerEnv` from the model and config and steps it |
| `src/<robot>/` | read-only copies: `git archive` of the robot's folder at the commit in `COMMIT.txt`, plus the built `.blend` |
| `dumps/`, `checks/` | dump files, check logs and pose sheets |

## What the exporter does

- **Bodies.** The hull (the rig's root body bone, free joint) and one body per bone of the leg chain. Every other bone
  (launchers, bays, arms, guns, masts, hoses, pistons, toe and heel pads, track pads) is folded into the nearest
  simulated ancestor in the rig's `PARENT` table, in the rest pose (everything closed and stowed).
- **Frames and joints.** A body sits on its bone's rest origin and is world-aligned at rest; the hinge axis is the
  rig's joint axis in the bone's rest frame; the joint is named after the bone. So a simulator angle is the rig's
  state value for that bone, same sign, radians. Limits come from the rig's `LIMITS` (PARTS.md); joints the rig
  mirrors on the right side (`SIGNED`, or `mirror_right` in the description) get their limits flipped there.
- **Linkages.** A joint that a tie rod slaves to another (`"coupled": {"shin": ["shank", -1]}`) keeps its hinge and
  gets a joint equality. The trainer wants one actuator per hinge, so it also gets a do-nothing actuator
  (kp 1 N m/rad, 1 N m limit): one wasted action per coupled joint.
- **Mass and inertia.** `blender_dump.py` writes, per part, material and bone, the volume and surface area with their
  first and second moments. `export_robot.py` applies the build's own mass rule, restated in the description, to
  those: per material solid (volume x density) or plate (area x thickness x density), per part "hollow box or solid,
  whichever is lighter", per part "volume x fill factor by size", plus the build's lumps for unmodelled machinery
  (a lump gets the inertia of a 2000 kg/m3 sphere). Mass, centre of mass and inertia tensor of each body follow from
  the same distribution. A tensor that comes out non-physical (thin shells with mixed winding) is clamped and listed
  under `inertia_repaired`.
- **Feet.** The sole is the bounding rectangle of the lowest vertices (within `sole_tol`) carried by the foot body;
  it becomes a 6 cm thick contact box whose bottom is the sole (four contact points on flat ground), a site
  `foot.<leg>` at its centre (the trainer's foot point) and four sites `sole.<leg>.0..3` at its corners. If the rig's
  rest pose has the soles off z = 0 the hull is shifted so they stand on the ground (`ground_offset_z`).
- **Collision proxies.** Hull: bounding boxes of the eight heaviest bones folded into it. Legs: a capsule from each
  joint to the next. Robot parts do not collide with each other, only with the ground (as in the pilot).
- **Actuators** (invented, as in the pilot). Position servos. Torque limit per joint type = the largest of
  3 x the static torque standing on all feet, 1.5 x the torque that holds the rest pose on one foot (two-legged
  machines; measured with that foot welded to the world), and 0.9 x (weight / legs) x the distance from the joint axis
  to the farthest sole corner; capped at what the ground can feed into the joint through one sole (weight at the worst
  corner plus friction 0.8). kp = limit / 3 degrees, kv = 0.12 kp, joint armature = kp x (2 x timestep)^2, joint
  damping = kp / 10000. Control range = joint range widened by 3 degrees each side, so the full torque is available at
  a stop (a knee that rests on its stop needs it to stand). Which rule set each limit is in `torque_rule`.
- **Standing pose.** The rest pose; the `stand` keyframe's targets are the rest angles plus static torque / kp.
- **Config.** The ring crab's config with lengths scaled by hip height and impulses by mass; two-legged machines get
  an alternating gait, a 30 % swing, no centre-of-mass-margin reward and half the push. It is a starting point, not a
  tuned config.

## What a robot's build must provide

1. A rig module in the family pattern: `REST` (rest frame per bone, armature space), `PARENT`, `JOINT`
   (axis, state key, kind), `ORDER`, `LIMITS` in degrees keyed by the bone's base name, `base_state()`, `_fk`, `solve`,
   and `_leg_ik(st, P)` as the one place where foot targets become joint values (the bake switches it off).
   If limits are mirrored on the right side, a `SIGNED` tuple naming those joints.
2. A built `.blend` whose armature rest matches that module (the dump prints the worst difference for the simulated
   bones; all five are 0.00 mm) with every mesh parented to the armature and weighted to bones.
3. The part's original material names on the object after painting (a custom property) or in `<robot>_info.json`
   `part_list`, if the mass rule depends on material.
4. A mass rule that can be restated from geometry (density or plate thickness per material, fill factors, lumps with a
   bone and a point). Better: a committed per-bone table (mass, centre of mass, inertia) written by the build.
5. Which bones are the leg chain, which joints are slaved by a linkage and with what ratio, which are passive, which
   bone carries the sole. Today that is read out of PARTS.md by hand into the description.
6. Feet whose lowest vertices are the real contact surface.
7. Reference numbers to check against: total mass and centre of mass at rest, in a committed file.

## What each of the five was missing

| Robot | Missing or awkward | What was done |
|---|---|---|
| all five | No built `.blend` in git (build output, ignored), so "the committed model" is not a file. No per-bone inertia anywhere. Simulated-joint list, linkage ratios and passive joints only in PARTS.md prose. No direct-drive entry in `solve()`. | `.blend` copied from the worktree where the worktree was clean, rebuilt from the commit where it was not; inertia from mesh moments; description file written by hand; the bake hook is `_leg_ik` replaced by a no-op (checked, see below). |
| twincab | Per-bone mass only as rounded totals in `gen/mass.json` (ignored by git), no per-bone centre of mass; allowances are placed "at the bone's own centroid". Hock slaved by a tie rod. Ankle roll passive. Toe and heel pads sprung. No hip yaw. | Mass rule restated (36,363 kg reproduced). Hock = equality. Ankle roll powered. Pads rigid, part of the foot. |
| redstar | Rig module is not final on import: the build moves skirt bones and calls `finish_rest()`. Mass rule lives inside `build_redstar.py`. The rest pose has the soles 0.12 m under the ground (`SLACK`). Hip limits are in the left side's sense. Knee rests on its stop (0..66). Toe plate powered, heel roller. | `rig_init: finish_rest` in the description; ground offset; limits mirrored from `SIGNED`; toe and roller rigid, part of the foot; control range widened past the stop. |
| gunwalker | The armature object is lifted 0.30 m (`LEG_EXT`), rig coordinates are not world. Per-bone table only in `gen/` (ignored) and stale there. Hip abduction limits (-7 in, +14 out) are not mirrored in the rig's own limit check. Hock slaved; telescoping strut (0.12 m, sprung) between hock and ankle. Ankle roll passive. No hip yaw. | Dump works in world coordinates; mass rule restated (25,812 kg against 25,809); `mirror_right: [hip_ab]`; strut rigid at full length. |
| snowwalker | Worktree is mid round 3 with uncommitted rig and part changes, so its `.blend` is not the committed machine. Mass list only in `gen/mass.json` (ignored). Hock slaved; telescoping strut (0.16 m, sprung). Ankle roll free. No hip yaw. | `.blend` rebuilt from commit 6a5f71b in `export/src/snowwalker` (`--no-paint --no-export`; the build printed the notes' own 6,298 kg). Strut rigid. |
| pipebot | NOTES.md mass is two rounds old (122,400 kg); the committed `pipebot_mass.json` (126,442 kg) has per-bone mass and centre of mass but in the "drawing pose" total and no inertia. Feet are crawlers. Ankle roll free. | Reference centre of mass recomputed from the per-bone table in the rest pose. Each crawler is one rigid box (the track's ground run, 3.02 x 0.88 m): it cannot drive. |

## Baking simulator motion back onto a rig (written down, not implemented)

The pilot's `bake/bake_rollouts.py` is the pattern; only names change. Per frame of a rollout (`qpos` = hull position
3, hull quaternion w x y z, then the hinges in the order of `actuators` in the model info):

1. `st = R.base_state()`, then the action's own state for everything that is not a leg (waist, head, launchers).
2. Hull: the model's hull body is the rig bone `hull_bone` (pelvis; `body` for pipebot). With R = rotation of the hull
   quaternion and p = hull position: `st['px'], st['py'] = p.x - REST.x, p.y - REST.y`,
   `st['pz'] = p.z - ground_offset_z - REST.z` (REST = the hull bone's rest origin in rig coordinates; gunwalker's
   armature object stays lifted by 0.30 m, so subtract that from p.z as well), and `yaw, pitch, roll` = the Z-Y-X
   angles of R, because every rig builds the hull as `T(...) @ Rz(yaw) @ Ry(pitch) @ Rx(roll)`.
3. Joints: `st[<joint name>] = qpos value`. Names, state keys and signs are identical (`joints.<name>.rig_state_key`
   in the model info); no offsets, the rest pose is zero on both sides. Coupled joints (twincab `shin`, gunwalker and
   snowwalker `strut`) are in `qpos` too; write them as recorded or as ratio x driver.
4. Switch the foot solver off for the call: `R._leg_ik = lambda st, P: None`, then `W = R.solve(st, lines=...)` and
   key every bone as the build does. `check_robot.py` runs exactly this for two test poses per robot with the hull
   moved and turned, and compares all simulated bodies and the feet with the simulator ("rig solve() with the foot
   solver off" in the check log).
5. Per robot, what `_leg_ik` used to set besides the leg angles, and what the simulator does not have:
   - twincab: `toe.S`, `heel.S` (sprung pads: 0, or a small spring response to the contact flag); `tc_mech.pre` still runs.
   - redstar: `toe.S` (0 in stance). The build moves some rest frames (skirts, eye) and then calls `R.finish_rest()`
     (build_redstar.py, before the parts are made): a bake must run the same lines first, as the pilot's bake repeats
     the ring crab build's "pass 1".
   - gunwalker, snowwalker: `strut_rod.S` (the sliding strut, rigid in the simulator): 0, or for looks a compression
     proportional to the foot's load from the rollout's contact data; if it is not 0 the foot sits lower than in the
     simulator by that amount and the hull must be raised with it. gunwalker's `_spade` still runs.
   - pipebot: `guide.X = -0.5 * ankle.X` (hose guide arm), `track.X` (pad travel, 0 when walking).
6. A foot-lock pass as in the pilot (pin planted soles, re-solve the leg from the simulator's angles) is needed for
   the same reason as there: the simulator lets a loaded sole creep.

## Not in scope: wheeled and wheel-legged machines

They need, beyond the above: a wheel joint per wheel (continuous hinge, velocity actuator, not a position servo);
cylinder or ellipsoid contact geoms with rolling and torsional friction (condim 4 or 6) instead of sole boxes;
suspension travel as slide joints with springs; for the gun platform a steering model (or skid steer through
anisotropic friction); and trainer changes: wheel speed in the observation and action, no gait clock or foot-swing
rewards, slip defined against the wheel's rolling velocity instead of "a planted foot does not move".
