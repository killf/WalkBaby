# WalkBaby

RL training environments for the LeKiwi mobile manipulator and its SO-101 follower arm.
One MuJoCo simulation, one Gymnasium env, LeRobot's own SAC.

The first task: pick a 20 mm cube off the floor and drop it into the trash can
beside it. The cube's colour and position are redrawn whenever a scene is
drawn, so the wrist camera is load-bearing — the policy has to look.

## Layout

```
src/walkbaby/
├── scene/     the scene: one MJCF file (pick_cube.xml) plus the Python that
│              loads it, owns its configuration and writes the randomized
│              parameters into the compiled model
├── tasks/     the MDP, one module per task: PickCubeEnv, its rewards, its
│              randomization, registered as the Gymnasium env gym_walkbaby/pick_cube
└── train.py   the learning: the four sub-task stages, the CLIP instruction
               encoder, the SAC loop and the orchestration — one policy walks
               the stages of an episode — `python -m walkbaby.train`
```

## Commands

```bash
uv sync --extra cuda --extra lerobot
uv run --extra cuda --extra lerobot --with pytest pytest tests/ -q
MUJOCO_GL=egl uv run --extra cuda --extra lerobot python -m walkbaby.train train --steps 60 --device cpu --out logs/smoke
uv run --extra cuda --extra lerobot python -m walkbaby.train train --out logs/rl
uv run --extra cuda --extra lerobot python -m walkbaby.train play --out logs/rl
```

The 60-step smoke run checks collection. Use at least 64 steps to exercise a
SAC update. A new run replaces the log and checkpoint in its output directory;
use a separate directory per experiment. Logs include the final partial window.

Training and replay advance only on the current stage's reward threshold, with
300 steps for the entire episode. Replay uses deterministic actions by default;
use `--episodes` to set the number of trials (default 10), `--stochastic` to sample,
and `--seed` to select the first evaluation scene.
Keep `instructions.npz` alongside the checkpoint: it stores the exact four CLIP
vectors used in training.

The domain randomization is always on: the cube's pose, size and hue, the bin's
pose, size and hue, the ground style, the robot's colour and fingertip friction
are redrawn for every scene.

Conventions, invariants and how to read a run: [AGENTS.md](AGENTS.md).
Task design: [docs/task-design/pick-cube.md](docs/task-design/pick-cube.md).
