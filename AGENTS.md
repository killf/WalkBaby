# AGENTS.md

RL training environments for WalkBaby — the LeKiwi mobile manipulator and its
SO-101 follower arm — on plain [MuJoCo](https://mujoco.org) and LeRobot's own
RL stack. One environment at a time: the physics is one MuJoCo simulation, the
SAC algorithm is LeRobot's, and the policies are trained at 30 Hz, exported to
ONNX and deployed through LeRobot's `so101_follower` / `lekiwi` drivers. Sim2real
transfer is the whole point: every convention below exists because breaking it
produces a policy that works in the viewer and fails on hardware.

The first task is `pick_cube`: pick a 20 mm cube off the floor and drop it into
the trash can beside it. The cube's colour and position are redrawn whenever a
scene is drawn, so a state-only policy cannot solve it — the camera is
load-bearing, not decoration.

The design lives in [docs/](docs/): [task design](docs/task-design/pick-cube.md),
[project structure](docs/project-structure.md), [runtime and
deployment](docs/deployment-design/training-and-deployment.md). This file is the
contract: the rules below are the ones that break the policy when they break.

## Commands

```bash
uv sync --extra cuda --extra lerobot    # the GPU stack + LeRobot's RL stack
uv run --extra cuda --extra lerobot --with pytest pytest tests/ -q    # the smoke test
MUJOCO_GL=egl uv run --extra cuda --extra lerobot python -m walkbaby.train train --steps 60 --device cpu   # always run this first
uv run --extra cuda --extra lerobot python -m walkbaby.train train --out logs/rl
uv run --extra cuda --extra lerobot python -m walkbaby.train play --out logs/rl
```

The smoke test catches ~95 % of config errors in under a minute. Never launch a
long run without one. There is one environment, so a rollout's batch axis is
time: `--steps` is how many policy steps one run collects.

`--seed` pins a whole run: the scene draws, the policy's initial weights and
SAC's sampling. Without it two runs differ in their initial weights alone, and
the reach distance moves by 40 mm between them — so a change cannot be told
apart from luck.

One run trains **one policy** that walks the whole task, stage by stage:
reach → grasp → carry → release. The stage decides both the instruction the
policy reads and the reward term it is scored by. The stages share one episode,
because `lift` and `place` are gated on the gripper holding the cube, and the
gripping happens in the previous stage of the same episode. Four separately
trained policies cannot learn the last three stages: trained alone, the policy
never grasps the cube, so it never sees a reward.

`MUJOCO_GL` selects the GL backend: `glfw` on Windows, `egl` or `osmesa` on
Linux. The accelerator is an extra because torch is published per hardware
stack; `uv run` re-syncs the environment, so it must repeat the extra or the
GPU build is replaced by a CPU-only torch. The repository holds source, not
build artefacts: `.gitignore` ignores `__pycache__` and `*.py[cod]`.

## Repo map

`scene` owns the model — `scene/pick_cube.xml` plus the Python that writes a
run's parameters into the compiled model. `tasks` owns the MDP:
`tasks/pick_cube.py` holds the rewards, the randomization and the terminations
next to the thing they reward. `train.py` owns the learning: the four stages,
the CLIP instruction encoder, the SAC loop and the stage orchestration.
`scene` and `tasks` stay LeRobot-free; `train.py` is the one place that talks
to both. The ONNX file plus the observation/action contract remain the only
interface to the deployment side.

## Invariants — do not break these

- **Joint names are LeRobot's** (`shoulder_pan`, `shoulder_lift`, `elbow_flex`,
  `wrist_flex`, `wrist_roll`, `gripper`), because the arm model is Menagerie's
  `robotstudio_so101` and deployment drives LeRobot's `so101_follower`. Select
  joints, geoms and sites by name or regex — never by index.
- **The action is normalized per joint**: `0` is HOME, `+1` is that joint's
  upper limit, `-1` its lower limit (`PickCubeEnv._targets`). Every joint has
  its own scale: the gripper has 110° of travel and must close onto the cube's
  width, the arm joints 100°+ and must reach the cube and the bin. One global
  scale cannot do both — with `0.5 rad` everywhere the gripper stopped at
  38 mm and 7 of 12 sampled cube positions were out of reach. The deployment
  side must apply the same rule; the joint's own range and HOME are both in
  `so101/__init__.py`.
- **The joint target is rate-limited to 0.05 rad per joint per step from the
  measured position** (`MAX_RELATIVE_TARGET`). That is LeRobot's own rule:
  `so_follower.send_action` clamps every motor's goal to `max_relative_target`
  from the present position (`ensure_safe_goal_position`), so the environment
  copies it. The deployment driver must be set to the same value in its own
  units (`max_relative_target=2.86` degrees). Without the limit the target
  teleports across the joint's whole range every 1/30 s and every state
  transition is noise.
- **Control rate is 30 Hz**: `timestep=1/240` × `decimation=8` = 1/30 s. The
  model's own option is 0.005 s (200 Hz), which cannot divide 1/30 into an
  integer number of substeps — do not "simplify" it to 0.005 × 6, that is
  33.3 Hz. LeRobot's environments declare `fps: 30` and the real driver's loop
  ceiling is 30 Hz, so training and deployment share one rate. Changing it
  means retraining.
- **Every solver option the task depends on is written in the scene file.** An
  included file's `<option>` overrides the scene's, and an included file's
  `<compiler>` is ignored — so the arm's fragment carries neither, and the
  scene file sets the timestep, the solver iterations, the cone and the
  integrator itself. Leaving one out silently falls back to MuJoCo's default.
- **Every file path in the scene file is relative to the scene file.** MuJoCo
  resolves the assets of an included file twice, so a mesh or a texture
  declared in an included file is only found when the scene is loaded by an
  absolute path. That is why the arm's meshes and materials live in the scene
  file and only its bodies, defaults and servos are included. Moving a file
  path into an included file breaks
  `mujoco.MjModel.from_xml_path("src/walkbaby/scene/pick_cube.xml")`.
- **Whatever the training path scales, the exported ONNX has to scale.** Today
  that is only the image: LeRobot's `VanillaObservationProcessorStep` divides
  it by 255, and the state reaches the policy in the environment's own units.
  There is no mean/std normalizer in the pipeline yet — if one is added, it
  goes inside the graph, because in-sim play applies the training path anyway
  and would hide a missing one. Never hand-convert a checkpoint.
- **Policies are UNFILTERED** (no action low-pass in training). Don't add EMA
  filtering without a matched runtime flag and a transfer test.
- **Domain randomization must not accumulate.** It is always on, and the
  environment writes absolute values into the compiled model (friction, sizes,
  colours, positions), so a second draw cannot drift; a new DR function must
  restore-then-apply as well.
- **A reset never randomizes the scene.** `reset()` restores the initial state
  of the scene that is already in the model. `randomize_scene()` draws a new
  one and is called when the environment is created and at a training run's
  episode boundaries.
- **A step never resets.** When an episode ends the environment stays where it
  ended; the caller calls `reset()` to start the next one. Every caller —
  the runner, `play`, the scripts — resets explicitly.
- **`step(action)` commands the arm; `step_idle()` does not.** The viewer has
  no policy to draw an action from, so it steps through the physics without
  one and the arm holds its pose.
- **The actor never sees the cube pose.** Only the critic may. If the actor
  gets it, the policy stops looking at the image and the camera stops being
  load-bearing. The privileged vector reaches the critic through
  `train.PrivilegedCriticEncoder`, which reads the extra key
  `observation.privileged`. The actor's encoder does not know that key, so it
  cannot see it. Two consequences: the critic's encoder *wraps* the actor's
  and shares its weights, because the visual features have to be trained by
  the critic's TD loss (the strong signal) — splitting the two encoders and
  letting the actor's policy gradient train the visual encoder on its own
  pushed the reach distance from 104 mm to 176 mm after 4 000 steps — and the
  privileged key must not become an input of the exported ONNX, because the
  real robot has no idea where the cube is.
- **The privileged critic's benefit is not established.** Same seed, same
  scenes, same initial weights, the only difference being the privileged
  critic: over 12 000 steps the reach distance was 79.3 mm with it and
  82.4 mm without — the two curves run together. It is on by default because
  the task design asks for it, not because it was measured to help.
  `PRIVILEGED_CRITIC` in `train.py` turns it off; use `--seed` and several
  seeds before believing either number.
- **The actor's `agent_pos` carries the end-effector pose** (the pinch point's
  world position and the jaw closing direction, 6 numbers on top of the 18
  joint numbers). It is proprioception: it says where the hand is, not where
  the cube is, so the camera stays the only channel that carries the cube.
  Without it the policy must recover the forward kinematics from the joint
  angles and solve the inverse kinematics implicitly — measured over
  12 000 steps, such a policy never got closer to the cube than its starting
  distance.
- **The environment speaks Gymnasium.** `reset()` returns `(obs, info)`,
  `step(action)` returns `(obs, reward, terminated, truncated, info)`, and the
  observation uses the vocabulary Gymnasium and LeRobot share: `agent_pos`,
  `pixels.<camera>` and, when the caller adds it, `environment_state`. The
  weighted reward terms and the end conditions travel in `info["rewards"]` and
  `info["causes"]`. The env is registered as `gym_walkbaby/pick_cube`, and
  `train.py` declares that id to LeRobot — never hardcode the id twice.
- **A reset writes the state and calls `mj_forward`.** The environment owns the
  reset path: the state is written first, then the forward pass. The scene's
  randomization is written into the model by `randomize_scene()`, not by the
  reset, and the step never resets.
- **The surfaces are photographs.** The ground and the trash can carry vendored
  CC0 photographs. A style without a texture renders as a flat colour, and the
  policy learns from exactly what the camera sees.
- **The trash can stands upright.** Its rotation is written out when it is
  placed, so it can never end up tilted or upside down. All four walls reach
  the same height, so the cube goes in from above.
- **The trash can's geometry belongs to the scene file.** `trash/open_box.xml`
  is the only place its numbers are written down; the environment reads the
  clear width and the rim back from the compiled model, and a different width
  is a scaling of it. Never write those numbers a second time in Python.
- **The trash can is a free rigid body, not scenery.** It carries a
  `<freejoint>` and its mass comes from the geoms' density (63 g), so the
  gripper can shove it and the cube's impact moves it. Three consequences for
  the task code: a reset restores the trash's pose **and** its velocity — a
  `qpos` write alone leaves the basket drifting; the scene's randomization
  writes the reset pose into `model.qpos0` (`body_pos` does not reach it: a
  free-joint body's live pose comes from `qpos`); and the success criterion
  reads the trash's live pose (`data.xpos`), never the position the scene was
  drawn at. Its friction with the floor is `mu = 1`, so light contact leaves
  it standing and a firm shove slides it.

## The scene is a parameter

The scene itself is one file, `scene/pick_cube.xml`: the arm, the floor, the
cube, the trash can, the lights, the sensors and every solver option. The
environment loads it and randomizes it in place — `PickCubeConfig` says what
one particular run wants from that scene, `RandomizationConfig` (in the task)
says how far it may drift. The parameters and their ranges are in
[task design §9](docs/task-design/pick-cube.md).

A scene is drawn when the environment is created and again at each episode
boundary of a training run. A reset replays the scene that is already in the
model, so the same picture comes back episode after episode. Every ground
style is compiled into the model, so switching between them is a write, not a
rebuild; the trash can's design is not: it is fixed when the scene is built, so
changing it means a new model.

## Penalty sign convention

Every cost in the task returns **≤ 0** and takes a **POSITIVE** weight; every
reward returns **≥ 0** and also takes a positive weight. There is no second
convention to remember, and a sign error cannot double-negate into a reward for
the violation.

**The infallible check: on every run, every `reward/<penalty>` column in
`logs/rl/progress.csv` must be ≤ 0.** The weights live in
`REWARD_WEIGHTS`; every one of them is positive.

## Reward design — rules that were each learned the hard way

- **RL optimizes the letter of the reward.** Every under-specified degree of
  freedom will be exploited. Encode what counts as the behaviour in hard
  state-based gates, not in small penalty nudges.
- **Never gate a positive reward on being in a bad state** — the policy parks in
  the cheapest qualifying pose and farms it.
- **A stage must advance on the reward it is scored by.** Each stage's `done`
  term is its own `reward` term. If a stage is scored for one thing and has to
  produce another to move on, it parks in the cheaper one and never advances —
  measured on this scene: a reach stage that had to *grasp* to advance but was
  only scored for *reaching* sat in that stage for 2 300 steps.
- **No jackpots:** any "reach X" reward must be rate-limited or staged. An
  arrival state that then pays per step buys arbitrary violence.
- **Gates must measure the thing, not a proxy.** `lift` and `place` are gated
  on jaw–cube contact so that pushing the cube along the floor pays nothing.
  `lift` measures the height **gained** above the cube's resting height, not
  the height above the floor — a cube lying on the floor already has its
  centre 15 mm up, so `exp(−h²/σ²)` would score that 0.914. `grasp` means
  *holding*, not touching: the jaws are 74.5 mm apart at HOME, so contact
  alone only means the policy bumped the cube. `place` points above the bin's
  rim, so "carry it over" means carrying it high.
- **Regularizers come in two kinds.** Motion-blockers penalize what the motion
  physically requires — keep them low. Smoothness (`action_rate`) damps jitter
  without blocking slow big motions — safe to weight, but introduce it AFTER
  skill discovery (curriculum from ~0). `JOINT_VEL_CURRICULUM` does this: it is
  keyed on the **environment step count** (0 / 25k / 50k for a 100k-step run),
  not on the episode count, because an untrained policy's episodes are short
  and the episode count races ahead for reasons that have nothing to do with
  learning.
- **Compare reward mass, not weights, when copying regularizers between envs.**
  SAC sees relative advantage.
- **Tracking Gaussian std:** ≈ the error you still care about, not the max error.

## Training ops & reading a run

- Logs in `logs/rl/progress.csv`, one row per 100 steps; the policy lands next
  to it (`save_pretrained`, so `model.safetensors` + `config.json`).
- The row is `step,stage,reward/<term>,terminated/<cause>,diagnostic/<name>`.
  `reward/<term>` is the mean of the WEIGHTED values the scene reported over
  that window, so the signs can be read straight off the file.
  `terminated/<cause>` counts the episodes that ended on that cause within the
  window. `stage` is the stage the run had reached when the window closed.
- **Read `diagnostic/pinch_distance`, not `reward/reach`, to judge progress.**
  The reach kernels are on a curriculum, so when they tighten the same distance
  buys a smaller reward: `reward/reach` cannot tell a policy that got worse
  from a scale that got stricter. The diagnostic columns are raw metres and
  radians, so they compare across stages.
- The scalar the RL optimizes is the current stage's positive terms **plus
  every penalty** (`pick_cube.subtask_reward`). A stage pays every term up to
  its own — the prerequisites included, so the policy stays where the stage
  needs it — but never a later stage's term, so it cannot farm a cheaper
  reward that belongs further down the sequence. A stage that needs a gate
  (`grasp` before `lift`) has to pay that gate, or the policy never sees a
  gradient towards closing the jaws.
- `info["causes"]` says why an episode ended. An untrained policy ends most of
  its episodes on `ee_workspace_collision` within a few steps; that is the arm
  being thrown at the floor, not a bug.
- **Measure before theorizing.** When a run "fails", evaluate the actual
  checkpoint with `play` before changing rewards. Sim metrics can pass while
  the frames fail the human eye.
- **The reward's own scales can be a curriculum.** `reach` has two kernels — the
  distance to the cube and the angle between the closing direction and the
  cube's face normals — and both have to end up tight enough for a real grip.
  Started tight, the reward sat at 1e-3 for 2 000 steps: the policy was 20 cm
  away and got nothing to learn from. They now start wide and tighten with the
  run's progress ratio (`REACH_CURRICULUM`). Tighten gently: a step that
  shrinks the kernel faster than the policy improves cuts the signal it is
  currently learning from.
- Report what rollouts actually show, not "it works".

## Sim2real footguns

- **Verify grasp geometry in sim before training.** The jaw body sits ≈ 6.6 mm
  below the pinch point, the STS3215 needs ≈ 1.5 s of simulated time to close
  through 110°, and the closing is an arc that scoops the cube up. Measured in
  this repository's scene: a 20 mm cube is pinched by the flat pads 8 times out
  of 9 and is carried; 30 mm is pinched by an edge and drops as soon as the arm
  rises; under 20 mm the jaws close past the cube and squeeze it out. The smoke
  test measures the clearance and pins the grasp
  ([§3.3](docs/task-design/pick-cube.md)).
- **The pinch point is a site, and the grip means opposed normals.** The
  `pinch_point` site is where the cube's centre has to be; the camera-facing
  `gripperframe` sits 12 mm off it along the closing direction, so aiming at
  it misses the cube. "Grasped" means both jaws touch the cube *and* push it
  in opposite directions — a touch on one corner is not a grasp, and the cube
  falls out of it.
- **The jaws must close across a face, not across a corner.** The closing
  direction is the gripper body's x axis; it has to be within ~25° of one of
  the cube's face normals. `reach` pays for that angle as well as for the
  distance, because a cube pinched across a corner is unreliable.
- **The arm model's own mass is the reference.** Menagerie says 0.485 kg for the
  arm links; the LeKiwi URDF claims 5.2 kg and is not used.
- **Actuators are the model's own STS3215 servos** (the XML actuators, driven
  directly), not a DC-motor model. The BAM-identified parameters are recorded in
  [task design §2.4](docs/task-design/pick-cube.md) for a later fidelity
  upgrade, which needs the real kit's supply voltage and measured command delay.
- **Keep `pyproject.toml` honest.** `torch` and `torchvision` must stay DIRECT
  dependencies with `[tool.uv.sources]` index bindings, because uv applies
  sources to direct dependencies only. Both point at the cu128 index.
- **The exported ONNX takes raw observations**: a state vector in the
  environment's units and an image in `[0, 255]`. The `/255` scaling is inside
  the graph; the deployment side must not apply it.
