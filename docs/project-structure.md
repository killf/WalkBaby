# WalkBaby Project Structure

WalkBaby is a reinforcement-learning training repository for the LeKiwi mobile manipulator and its SO-101 follower arm. Engineering conventions follow `microduck_rl`. The training stack is **plain MuJoCo + LeRobot's RL stack**: one MuJoCo simulation per environment, SAC and the Gaussian actor come from `lerobot.rl`, and deployment goes through **LeRobot's** robot drivers.

The `arm_only` embodiment of the first task is implemented under `src/walkbaby/` and registered as the Gymnasium env `gym_walkbaby/pick_cube`. The `lekiwi` embodiment and the deployment bridge are designed here but not implemented yet.

Task detail: [Task Design / Pick the Cube and Place It in the Box](task-design/pick-cube.md). Runtime, commands and robot interface: [Deployment Design / Training and Deployment](deployment-design/training-and-deployment.md). Network layout: [pick-cube-policy-architecture.drawio](pick-cube-policy-architecture.drawio).

Annotation convention: **[confirmed]** backed by code, a file or a measurement; **[proposed]** this round's recommendation, awaiting the user's decision; **[open]** blocks implementation.

## 1. Scope of the first release

### 1.1 In scope

| Item | Content |
| --- | --- |
| Embodiments | `arm_only` (follower arm, base fixed on the floor) is implemented. `lekiwi` (arm + three-wheel omni base) is designed, not implemented |
| Task | Pick a 20 mm cube off the floor and place it into the trash can beside it; the cube's colour and position are redrawn whenever a scene is drawn |
| Observation | Wrist-camera image, joint state and the sub-task's instruction — the shape LeRobot's ecosystem expects |
| Training | One MuJoCo simulation per environment, physics on the CPU, SAC on LeRobot's own RL stack, no other framework |
| Deployment | LeRobot `so101_follower` / `lekiwi` drivers, policy exported to ONNX |
| Verification | Model/geometry invariants → local training → replay frames and success-rate statistics |

### 1.2 Out of scope

Assembly of bricks, placing the cube at a marked goal, real-robot bring-up, base navigation and SLAM. The code layout leaves room for them; the first release does not implement them.

### 1.3 Starting point and reusable assets

| Asset | Source | License | Use |
| --- | --- | --- | --- |
| WalkBaby repository | this repository | Apache-2.0 | Training stack, task, docs |
| `microduck_rl` | pollen-robotics | Apache-2.0 | Directory conventions, task registration, reward-design rules |
| **Menagerie `robotstudio_so101`** | google-deepmind/mujoco_menagerie | Apache-2.0 | **Arm MJCF for both embodiments**; joint names are identical to LeRobot's `so101_follower` |
| **LeRobot EnvHub `lerobot/so101-tabletop-mujoco`** | huggingface (HF Space) | Apache-2.0 | **Reference for scene layout, action/observation conventions and the grasp test protocol** |
| LeKiwi URDF and meshes | LeKiwi repository | Apache-2.0 | Geometry source for the base, wheels and cameras |
| lerobot LeKiwi driver | huggingface/lerobot | Apache-2.0 | Joint naming, base kinematics constants, real-robot interface |

### 1.4 Assets deliberately dropped

| Asset | Why it is dropped |
| --- | --- |
| `better-actuator-models` (BAM) | It pins `mjlab`, `mujoco-warp` and `warp-lang`, none of which are dependencies of this repository any more. Its STS3215 identification results are reused as *parameters* instead — see [Task Design §2.4](task-design/pick-cube.md) |
| Menagerie `trs_so_arm100` | Joint names (`Rotation`, `Pitch`, …) do not match LeRobot's `so101_follower` (`shoulder_pan`, …), which would add a translation layer on the deployment bridge |

## 2. Directory tree

One uv project: training only. The deployment side lives in LeRobot and consumes the exported ONNX file, so there is no second project in this repository.

```
WalkBaby/
├── pyproject.toml                    # deps (mujoco, numpy, gymnasium), cuda/lerobot/export extras
├── uv.lock
├── Dockerfile                        # CUDA + uv, used for cluster training
├── .dockerignore
├── AGENTS.md                         # conventions (ported from microduck_rl, adapted)
├── README.md
├── k8s.example.yaml                  # the training Job manifest; copy to the
│                                     # untracked k8s.yaml and edit it
├── docs/
│   ├── project-structure.md
│   ├── task-design/pick-cube.md
│   ├── deployment-design/training-and-deployment.md
│   └── pick-cube-policy-architecture.drawio
├── src/walkbaby/
│   ├── scene/
│   │   ├── pick_cube.xml            # THE SCENE: one MJCF file MuJoCo can load on its own
│   │   ├── __init__.py              # the only Python in the scene: loads that file, owns
│   │   │                            # the configuration, writes the randomized parameters
│   │   │                            # into the compiled model, and draws the wrist camera
│   │   ├── so101/                   # Menagerie SO-101: the fragment the scene includes,
│   │   │                            # its meshes, its LICENSE (Apache-2.0), and the arm's
│   │   │                            # names and HOME pose in __init__.py
│   │   ├── ground/assets/           # the ten CC0 photographs of real surfaces
│   │   └── trash/                   # the trash can the cube goes into: open_box.xml,
│   │                                # its photograph and its licence
│   ├── tasks/
│   │   ├── __init__.py               # the task package
│   │   └── pick_cube.py              # tuned constants + PickCubeEnv: model, step loop,
│   │                                # randomization, rewards and terminations; a Gymnasium
│   │                                # env, registered as gym_walkbaby/pick_cube
│   └── train.py                       # the four sub-task stages, the CLIP encoder, the
│                                      # scene in Gymnasium's vocabulary, the SAC loop,
│                                      # the stage orchestration, and the environment as
│                                      # LeRobot's EnvConfig describes it:
│                                      # `python -m walkbaby.train` has a train and a
│                                      # play mode
└── tests/test_smoke.py               # one smoke test: the scene, the task, the policy, the log
```

## 3. Module layering and dependency direction

Dependencies point one way: `train` → `tasks` → `scene` → `mujoco`.

- `scene/` owns the model: `pick_cube.xml` describes the scene — the arm, the floor, the cube, the trash can, the render groups and the photographs — and `__init__.py` is the only Python there: it loads that file, owns the scene's configuration and writes the parameters a run randomizes into the compiled model.
- `tasks/` owns the MDP, one module per task: `PickCubeEnv` owns the model, the physics, the camera and the episode loop, and holds its own rewards, terminations and randomization as methods — there is no separate reward module, so a reward cannot drift away from the task that uses it.
- `train.py` owns the decomposition of that MDP into language-conditioned stages, and the learning on top of it. It is also where LeRobot's glue lives: the environment is built by its gym id, and `EnvConfig` declares that id to LeRobot's tooling.
- `tests/` depends on the whole stack, and needs no GPU for the scene part.
- `scene/` and `tasks/` stay LeRobot-free; `train.py` is the one place that talks to both: it reads the scene through the task's own interface and speaks LeRobot's. The ONNX file and the observation/action contract are the only interface to the deployment side.

## 4. Shared versus per-embodiment differences

| Item | `arm_only` (implemented) | `lekiwi` (designed) |
| --- | --- | --- |
| Arm subtree | The six `robotstudio_so101` joints, same sites and collision geoms | Same |
| Base | None; the arm base is bolted to the floor | Three omni wheels + chassis body |
| Action dimension | 6 (5 arm joints + gripper) | 9 (arm 6 + base velocity 3) |
| Camera observations | wrist | wrist |
| Actuators | 6 STS3215 | 6 STS3215 + base velocity actuators |

The observation is split by role rather than by embodiment: the actor gets 24 numbers (joint position relative to HOME, joint velocity, previous action, end-effector pose), the wrist image and the sub-task's instruction; the critic gets the same observation plus the cube's position, which the actor never sees. When `lekiwi` is added, the base command goes into its own slot in both vectors rather than being dropped, so one task definition serves both embodiments.

The vocabulary is the one Gymnasium and LeRobot share: `agent_pos` (the actor's
24 numbers), `pixels.wrist_cam` (the wrist image) and, when the policy is
conditioned on an instruction, `environment_state` (the CLIP embedding of the
sub-task's prompt). The cube's position is not in the observation: it sits on
the environment as `critic_state` and reaches the critic through the extra key
`observation.privileged`, which the actor's encoder does not read.

## 5. Configuration and test conventions

### 5.1 Configuration

| Variable | Purpose | Required |
| --- | --- | --- |
| `MUJOCO_GL` | GL backend for the wrist camera: `glfw` on Windows, `egl` or `osmesa` on Linux | Yes, wherever rendering is used |
| `CUDA_VISIBLE_DEVICES` | Selecting the training GPU | No |
| `KUBECONFIG` | Path to the cluster config used for GPU job submission | Only for cluster training |

No second variable is introduced for a concern an existing one already covers. Secrets enter through Kubernetes Secrets, never through image layers or committed files. Training logs are local CSV files; no experiment tracker is configured.

### 5.2 Tests

`uv run --extra cuda --extra lerobot --with pytest pytest tests/ -q` runs one
smoke test on the real scene: the control rate is 30 Hz, the observation fits
the space it declares, the actor's observation does not change when the cube
moves while the critic's does, every weighted penalty is ≤ 0, the open gripper
clears the cube, the trash can holds it, and the policy acts and the log comes
out. Everything else the repository asserts about itself is written down in
`AGENTS.md` and in the code's own docstrings.

### 5.3 Invariants

- Joint names follow LeRobot naming (`shoulder_pan`, …), so the simulated and real joint dictionaries align directly; observations, actions and rewards select joints by name.
- The export path is not implemented yet. When it exists it has to bake in whatever the training path scales — today that is the `/255` image scaling, done by LeRobot's own observation processor.
- The policy gets no action low-pass filter; training and deployment must match.
- Domain randomization must not accumulate, and a reset never draws a new scene.
- A step never resets; the caller calls `reset()` when an episode ends.
- The actor never sees the cube pose; only the critic does, through the key `observation.privileged` that the actor's encoder does not read.
- The joint target is rate-limited to 0.05 rad per joint per step from the measured position, the same rule LeRobot's driver applies (`max_relative_target`).
- On every run, every `reward/<penalty>` column in `logs/rl/progress.csv` is ≤ 0.
- The action is normalized per joint: `0` is HOME, `±1` is that joint's limit. One global scale cannot serve both the gripper (which must close onto the cube) and the arm (which must turn to reach the cube).
- `grasp` means the cube is pinched between the two jaws — both touch it and their normals oppose. `lift` is a ramp from the floor, so a cube lying on the floor scores zero. `reach` pays for the position *and* for the closing angle against the cube's faces.
- The scalar the RL optimizes is the current stage's own positive terms plus every penalty (`pick_cube.subtask_reward`); the other stages' positive terms are never paid, and a stage that needs a gate also pays that gate.
- A time-limit truncation is not a termination: the transition is stored with `done=False` so the critic still bootstraps from the truncated next state.
- The replay buffer holds `min(steps, 10 000)` transitions. Each one stores two 128×96 float32 images, so a 100 000-step run would otherwise need ~30 GB of RAM.

## 6. First-release scenario

One thread links entry point, data and result:

1. `uv sync --extra cuda --extra lerobot` creates the environment.
2. `uv run --extra cuda --extra lerobot --with pytest pytest tests/ -q` passes the smoke test.
3. `MUJOCO_GL=egl uv run --extra cuda --extra lerobot python -m walkbaby.train train --steps 60 --device cpu` smoke-tests shapes, NaN and reward signs locally.
4. `uv run --extra cuda --extra lerobot python -m walkbaby.train train --out logs/rl --dr` trains; metrics land in `logs/rl/progress.csv`, the policy next to it.
5. `uv run --extra cuda --extra lerobot python -m walkbaby.train play --out logs/rl --episodes 10` replays the trained policy and counts how many stages it finishes.
6. Cluster training on a GPU node through the container image: copy `k8s.example.yaml` to the untracked `k8s.yaml`, edit namespace, image and scheduling, then `kubectl apply -f k8s.yaml`.

## 7. Open items

| ID | Question | Blocks | Recommendation |
| --- | --- | --- | --- |
| D1 | Cluster access for GPU training | Steps 4–6 | The Job manifest is in the repository; the local copy needs the namespace, image, log PVC and node affinity of the target cluster |
| D2 | Real arm model: SO-ARM100 or SO-ARM101 | Calibration of the arm zero and direction | Assume SO-101; Menagerie `robotstudio_so101` is the SO-101 model and matches LeRobot's `so101_follower` naming. Confirm against the physical kit |
| D3 | Target object and its placement | Task design | Settled: a 20 mm target cube on the floor (re-measured: see Task Design §3.3), placed into the trash can beside it. See [Task Design §3](task-design/pick-cube.md) |
| D4 | Whether the first release ships `arm_only` only | Milestone order | Yes: `arm_only` is the only implemented embodiment |
| D8 | Camera resolution and encoder for the policy | Observation configuration | Settled: the wrist camera at 128×96, read by LeRobot's own image encoder inside `GaussianActorPolicy`. See [Task Design §4](task-design/pick-cube.md) |
| D9 | Trash can size and position | Scene and the `place` reward | LeRobot's proportions (inner 90 mm, rim 35 mm) work for a 20 mm cube; the geometry lives in `trash/open_box.xml` and the width is scaled, not re-written |
| D10 | The cube's real mass and material | Grasp force and DR ranges | Measure before training |
| D11 | Carry the cube over the bin and release it with a scripted trajectory | [Task Design §3.3](task-design/pick-cube.md) | The grasp and the lift are re-measured in this repository's scene and pinned by the smoke test; the carry and the release are not |
