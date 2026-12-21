# WalkBaby

RL training environments for the LeKiwi mobile manipulator and its SO-101 follower arm.
One MuJoCo simulation, one Gymnasium env, LeRobot's own SAC.

The first task: find the requested 20 mm cube among red, green, blue and yellow
cubes, point the gripper at it, then pick it up and drop it into the trash can.
Every instruction names the target colour. Only the critic gets its position.

## Layout

```
src/walkbaby/
├── scene/             MJCF, assets and model writers, including pick_cube.py
├── tasks/__init__.py   Task: shared step, reset and scoring contract
├── tasks/pick_cube.py  physics, observations, initialization, rewards and four stages
└── train.py           CLIP, LeRobot SAC, replay buffer, logs and checkpoints
```

## Commands

```bash
uv sync --extra cuda --extra lerobot
uv run --extra cuda --extra lerobot --with pytest pytest tests/ -q
MUJOCO_GL=egl uv run --extra cuda --extra lerobot python -m walkbaby.train --steps 60 --device cpu --out logs/smoke
uv run --extra cuda --extra lerobot python -m walkbaby.train --out logs/rl
```

The 60-step smoke run checks collection. Use at least 64 steps to exercise a
SAC update. A new run replaces the log and checkpoint in its output directory;
use a separate directory per experiment. Logs include the final partial window.

## Training by stage

One SAC policy, optimizer and replay buffer train in order: **reach → grasp →
carry → release**. Each phase gets at least an equal share of the total step
budget (rounded down). To advance, the policy must also meet that phase's
reward threshold for every requested colour and be meeting it at the transition.
If a phase takes longer, less time remains for later ones. Each episode starts
at reach, even in carry training: the policy must actually find and grasp the
cube before carrying it. The episode limit is 300 steps, not 300 per stage.

- `--through reach` trains visual search and pointing only.
  `--through grasp` trains reach first, then grasp. The default is `release`.
- Omit `--target-color` to learn all four colours. Use `--target-color red`
  (or `green`, `blue`, `yellow`) for a single target. All four cubes remain in
  the scene. Use `--seed` to reproduce the scene sequence.
- Keep `instructions.npz` alongside the checkpoint: it stores the 16 CLIP vectors.
- In `progress.csv`, `training_stage` is the curriculum phase, `stage` the last
  executed instruction, and `diagnostic/active_*` the fraction of the window
  spent on each instruction. For reach, track `diagnostic/target_visible` and
  `diagnostic/aim_error` (metres), not just distance to the pinch point.

Each scene redraws cube positions, yaw, shared size tolerance, target selection,
bin pose, size and hue, ground style, robot colour and fingertip friction.
Cube colours are fixed in the scene XML. Reset restores the same draw.

Conventions, invariants and how to read a run: [AGENTS.md](AGENTS.md).
Task design: [docs/task-design/pick-cube.md](docs/task-design/pick-cube.md).
