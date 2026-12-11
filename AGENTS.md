# AGENTS.md

RL training environments for WalkBaby — the LeKiwi mobile manipulator and its
SO-101 follower arm — on plain [MuJoCo](https://mujoco.org) and PyTorch. One
environment at a time: the physics is one MuJoCo simulation, PPO is implemented
here, and the policies are trained at 30 Hz, exported to ONNX and deployed
through LeRobot's `so101_follower` / `lekiwi` drivers. Sim2real transfer is the
whole point: every convention below exists because breaking it produces a
policy that works in the viewer and fails on hardware.

The first task is `WalkBaby-PickCube-ArmOnly`: pick a 30 mm cube off the floor
and drop it into the trash can beside it. There is one cube and one trash can;
the cube's colour and position are redrawn whenever a scene is drawn, so a
state-only policy cannot solve it — the camera is load-bearing, not decoration.

## Commands

```bash
uv sync --extra cuda        # NVIDIA build (cluster)
uv sync --extra rocm        # AMD ROCm build: GPU runs the policy, physics stays on the CPU
uv sync --extra rocm --extra export    # adds onnx, needed only to export a policy
uv run --extra rocm list-envs
uv run --extra rocm --with pytest pytest tests/          # CPU invariants, no GPU needed
uv run --extra rocm train WalkBaby-PickCube-ArmOnly --max-iterations 5 --num-steps 8   # SMOKE TEST — always run first
uv run --extra rocm train WalkBaby-PickCube-ArmOnly --num-steps 512
uv run --extra rocm play WalkBaby-PickCube-ArmOnly --checkpoint logs/walkbaby_pick_cube/model_XXXX.pt
uv run --extra rocm train WalkBaby-PickCube-ArmOnly --checkpoint model_XXXX.pt --resume
```

A 5-iteration smoke test catches ~95 % of config errors in under a minute. Never
launch a long run without one. There is one environment, so a rollout's batch
axis is time: `--num-steps` is how many policy steps one iteration collects.

The accelerator is an extra because torch is published per hardware stack and
the two stacks cannot be installed side by side. `uv.lock` carries both
variants at once. `uv run` re-syncs the environment, so it must repeat the
extra — without it the accelerator build is removed and a CPU-only torch is
installed instead.

`MUJOCO_GL` selects the GL backend for rendering: `glfw` on Windows (the only
one the wheels ship there), `egl` or `osmesa` on Linux.

## Repo map

- `src/walkbaby/scene/pick_cube.xml` — **the scene**. One MJCF file that
  describes the whole scene: the solver options, the arm, the floor, the cube,
  the trash can, the lights and the contact sensors. MuJoCo loads it on its
  own, without this package.
- `src/walkbaby/scene/assemble.py` — loads that file, writes the configuration
  into the compiled model, sorts the geoms into render buckets and owns the
  scene's configuration (`SceneConfig`, `RandomizationConfig`).
- `src/walkbaby/scene/fragments.py` — writes the two files the scene file
  includes: the arm and the trash can, both from their own source.
- `scripts/generate_scene_fragments.py` — writes those two files; `--check`
  fails when they are out of date.
- `src/walkbaby/scene/render.py` — wrist-camera rendering with bucket culling.
- `src/walkbaby/scene/material.py` — the RGB role every textured surface reads
  its diffuse colour from.
- `src/walkbaby/scene/so101/` — MuJoCo Menagerie `robotstudio_so101`, vendored
  unchanged with its LICENSE, plus `so101_fragment.xml`, the copy of it the
  scene includes (its bodies, its defaults and its servos — no file paths, see
  the invariants); `__init__.py` holds the arm's names, HOME pose and joint /
  geom / site patterns.
- `src/walkbaby/scene/ground/` — the ground the whole scene stands on: ten
  photographic styles in `textures.py`, the vendored CC0 photographs and their
  licence in `assets/`, the sizes and the material bindings in `__init__.py`.
- `src/walkbaby/scene/trash/` — the trash can the cube goes into:
  `open_box.xml`, the design the scene compiles, with the woven-basket
  photograph and its licence in `assets/`. It is a free rigid body (see the
  invariants).
- `src/walkbaby/tasks/pick_cube.py` — the task: tuned constants at the top, then
  `PickCubeEnv`, which owns the model, the physics, the camera and the episode
  bookkeeping and holds its randomization, reset, step, observation, reward and
  termination code. **The rewards live here**, next to the thing they reward.
- `src/walkbaby/tasks/__init__.py` — task registry.
- `src/walkbaby/rl/` — `normalizer.py` (running statistics), `vision.py`
  (spatial-softmax CNN), `policy.py` (actor and critic), `ppo.py` (rollout buffer
  and update), `runner.py` (training loop, CSV log, checkpoints), `export.py`
  (ONNX).
- `src/walkbaby/cli/` — `train`, `play`, `list-envs`.
- `tests/` — model-invariant and task-invariant tests (CPU, no GPU needed).

Dependencies point one way: `cli` → `rl` → `tasks` → `scene` → `mujoco`.
Nothing in `src/walkbaby/` imports LeRobot; the ONNX file plus the
observation/action contract are the only interface to the deployment side.

## Invariants — do not break these

- **Joint names are LeRobot's** (`shoulder_pan`, `shoulder_lift`, `elbow_flex`,
  `wrist_flex`, `wrist_roll`, `gripper`), because the arm model is Menagerie's
  `robotstudio_so101` and deployment drives LeRobot's `so101_follower`. Select
  joints, geoms and sites by name or regex — never by index.
- **Control rate is 30 Hz**: `timestep=1/240` × `decimation=8` = 1/30 s. The
  model's own option is 0.005 s (200 Hz), which cannot divide 1/30 into an
  integer number of substeps — do not "simplify" it back to 0.005 × 6, that is
  33.3 Hz. LeRobot's environments declare `fps: 30` and the real driver's loop
  ceiling is 30 Hz, so training and deployment share one rate with no
  resampling. Changing it means retraining.
- **Every solver option the task depends on is written in the scene file.** An
  included file's `<option>` overrides the scene's, and an included file's
  `<compiler>` is ignored — so the arm's fragment carries neither, and the
  scene file sets the timestep, the solver iterations, the cone and the
  integrator itself. Leaving one out silently falls back to MuJoCo's default.
  `tests/` locks them.
- **Every file path in the scene file is relative to the scene file.** MuJoCo
  resolves the assets of an included file twice — against the including file's
  directory and once more against the model's own directory — so a mesh or a
  texture declared in an included file is only found when the scene is loaded
  by an absolute path. That is why the arm's meshes and materials live in the
  scene file and only its bodies, defaults and servos are included. Moving a
  file path into an included file breaks `mujoco.MjModel.from_xml_path("src/walkbaby/scene/pick_cube.xml")`.
- **Obs normalization is ON** → the normalizer must be baked into the exported
  ONNX. In-sim play hides the bug (it applies the normalizer anyway), so never
  hand-convert a checkpoint.
- **Policies are UNFILTERED** (no action low-pass in training). Don't add EMA
  filtering without a matched runtime flag and a transfer test.
- **Domain randomization must not accumulate.** The environment writes
  absolute values into the compiled model (friction, sizes, colours,
  positions), so a second draw cannot drift; a new DR function must
  restore-then-apply as well.
- **A reset never randomizes the scene.** `reset()` restores the initial state
  of the scene that is already in the model. `randomize_scene()` draws a new
  one and is called when the environment is created and at a training run's
  episode boundaries.
- **A step never resets.** When an episode ends the environment stays where it
  ended; the caller calls `reset()` to start the next one. Every caller —
  the runner, `play`, the viewer — resets explicitly.
- **`step(action)` commands the arm; `step_idle()` does not.** The viewer has
  no policy to draw an action from, so it steps through the physics without
  one and the arm holds its pose.
- **The actor never sees the cube pose.** Only the critic gets it. If the actor
  gets it, the policy stops looking at the image and the camera stops being
  load-bearing. `tests/` asserts this.
- **A reset writes the state and calls `mj_forward`.** The environment owns the
  reset path: the state is written first, then the forward pass. The scene's
  randomization is written into the model by `randomize_scene()`, not by the
  reset, and the step never resets.
- **The surfaces are photographs.** The ground and the trash can carry vendored
  CC0 photographs. A style without a texture renders as a flat colour, and the
  policy learns from exactly what the camera sees. `tests/` asserts that
  every ground style and the trash can carry a texture.
- **The trash can stands upright and faces the arm.** It has a front: the low
  wall of the `low_front` design is on the side the robot comes from. Its
  rotation is written out when it is placed, so it can never end up tilted or
  upside down. `tests/` asserts it.
- **The trash can is a free rigid body, not scenery.** It carries a
  `<freejoint>` and its mass comes from the geoms' density (63 g), so the
  gripper can shove it and the cube's impact moves it. Three consequences for
  the task code: a reset restores the trash's pose **and** its velocity — a
  `qpos` write alone leaves the basket drifting; the scene's randomization
  writes `body_pos`, which for a body with a free joint is its reset pose
  `qpos0`, not a live pose; and the success criterion reads the trash's live
  pose (`data.xpos`), never the position the scene was drawn at, because the
  basket moves. Its friction with the floor is `mu = 1`, so light contact
  leaves it standing and a firm shove slides it.

## The scene is a parameter

The scene itself is one file, `scene/pick_cube.xml`: the arm, the floor, the
cube, the trash can, the lights, the sensors and every solver option. The
environment loads it and randomizes it in place — `SceneConfig` says what one
particular run wants from that scene, `RandomizationConfig` says how far it may
drift. The parameters that exist:

| What | Where | How it is randomized |
| --- | --- | --- |
| Cube position, yaw | `CUBE_POSITION_RANGE`, `CUBE_YAW_RANGE` in the task | every scene drawn |
| Cube size | `CubeSpec.size` | every scene drawn, under `--dr` |
| Cube colour | `CubeSpec.color` | a random hue over the whole circle, every scene drawn |
| Trash can position | `TRASH_POSITION_RANGE` in the task | every scene drawn |
| Trash can size, colour | `TrashSpec` | every scene drawn, under `--dr` |
| Trash can design | `TrashSpec.design` | fixed: the scene file names the one design it compiles, and another design is another scene |
| Ground style | `SceneConfig.ground_style` | one of the ten styles, every scene drawn |
| Robot colour | `SceneConfig.robot_color` | hue, every scene drawn |

A scene is drawn when the environment is created and again at each episode
boundary of a training run. A reset replays the scene that is already in the
model, so the same picture comes back episode after episode.

Every ground style is compiled into the model, so switching between them is a
write, not a rebuild. The trash can's design is not: it is fixed when the scene
is built, so changing it means a new model.

## Penalty sign convention

Every cost in the task returns **≤ 0** and takes a **POSITIVE** weight; every
reward returns **≥ 0** and also takes a positive weight. There is no second
convention to remember, and a sign error cannot double-negate into a reward for
the violation.

**The infallible check: on every run, every `reward/<penalty>` column in
`logs/<experiment>/progress.csv` must be ≤ 0.** The weights live in
`REWARD_WEIGHTS`; `tests/` asserts they are all positive.

## Reward design — rules that were each learned the hard way

- **RL optimizes the letter of the reward.** Every under-specified degree of
  freedom will be exploited. Encode what counts as the behaviour in hard
  state-based gates, not in small penalty nudges.
- **Never gate a positive reward on being in a bad state** — the policy parks in
  the cheapest qualifying pose and farms it.
- **No jackpots:** any "reach X" reward must be rate-limited or staged. An
  arrival state that then pays per step buys arbitrary violence.
- **Gates must measure the thing, not a proxy.** `lift` and `place` are gated on
  jaw–cube contact so that pushing the cube along the floor pays nothing.
- **Regularizers come in two kinds.** Motion-blockers penalize what the motion
  physically requires — keep them low. Smoothness (`action_rate`) damps jitter
  without blocking slow big motions — safe to weight, but introduce it AFTER
  skill discovery (curriculum from ~0). `JOINT_VEL_CURRICULUM` does this.
- **Compare reward mass, not weights, when copying regularizers between envs.**
  PPO sees relative advantage.
- **Tracking Gaussian std:** ≈ the error you still care about, not the max error.

## Training ops & reading a run

- Logs in `logs/walkbaby_pick_cube/progress.csv`; checkpoints next to it;
  resume with `--checkpoint model_XXXX.pt --resume`.
- Watch per-iteration: `mean_reward` rising AND `mean_episode_length` behaving as
  the task demands; every `reward/<penalty>` ≤ 0; the MAIN task terms actually
  growing (total reward can rise purely on regularizers while the cube never
  moves). `reward/<term>` logs the WEIGHTED value.
- `terminated/<cause>` says why episodes ended. An untrained policy ends most of
  its episodes on `ee_workspace_collision` within a few steps, which makes
  `mean_episode_length` look alarmingly short; that is the arm being thrown at
  the floor, not a bug.
- **Measure before theorizing.** When a run "fails", evaluate the actual
  checkpoint headlessly before changing rewards. Sim metrics can pass while the
  frames fail the human eye — `play` writes them as PNGs, look at them.
- Report what rollouts actually show, not "it works".

## Sim2real footguns

- **Verify grasp geometry in sim before training.** The jaw body sits ≈ 6.6 mm
  below the pinch point, and the STS3215 needs ≈ 1.5 s of simulated time to
  close through 110°. Cubes under 20 mm get squeezed out; 30 mm is inside the
  working range. `tests/test_so101_model.py` locks the clearance.
- **The arm model's own mass is the reference.** Menagerie says 0.485 kg for the
  arm links; the LeKiwi URDF claims 5.2 kg and is not used.
- **Actuators are the model's own STS3215 servos** (the XML actuators, driven
  directly), not a DC-motor model. The BAM-identified parameters are recorded in
  `docs/task-design/pick-cube.md` §2.4 for a later fidelity upgrade, which needs
  the real kit's supply voltage and measured command delay.
- **A fresh `uv sync --frozen --extra <cuda|rocm>` is the ground truth** (the
  cluster runs one): anything that only works via manually-installed local
  packages will die remotely. Keep `pyproject.toml` honest.
- **Wheels are per-architecture and per-index.** `torch` must stay a DIRECT
  dependency with `[tool.uv.sources]` index bindings, because uv applies sources
  to direct dependencies only. The same rule applies to the ROCm runtime packages
  (`rocm*`, `amd-torch-device-*`): the `rocm` extra lists them explicitly.
- **The exported ONNX takes raw observations**: a state vector in the
  environment's units and an image in `[0, 255]`. The `/255` scaling and the
  normalizer are inside the graph; the deployment side must not apply either.
