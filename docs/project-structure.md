# WalkBaby Project Structure

WalkBaby is a reinforcement-learning training repository for the LeKiwi mobile manipulator and its SO-101 follower arm. Engineering conventions follow `microduck_rl`. The training stack is **plain MuJoCo + PyTorch**: one MuJoCo simulation per environment, PPO is implemented in this repository, and deployment goes through **LeRobot's** robot drivers.

The `arm_only` embodiment of the first task is implemented under `src/walkbaby/` and registered as `WalkBaby-PickCube-ArmOnly`. The `lekiwi` embodiment and the deployment bridge are designed here but not implemented yet.

Task detail: [Task Design / Pick the Cube and Place It in the Box](task-design/pick-cube.md). Runtime, commands and robot interface: [Deployment Design / Training and Deployment](deployment-design/training-and-deployment.md). Network layout: [pick-cube-policy-architecture.drawio](pick-cube-policy-architecture.drawio).

Annotation convention: **[confirmed]** backed by code, a file or a measurement; **[proposed]** this round's recommendation, awaiting the user's decision; **[open]** blocks implementation.

## 1. Scope of the first release

### 1.1 In scope

| Item | Content |
| --- | --- |
| Embodiments | `arm_only` (follower arm, base fixed on the floor) is implemented. `lekiwi` (arm + three-wheel omni base) is designed, not implemented |
| Task | Pick a 30 mm cube off the floor and place it into the trash can beside it; the cube's colour and position are redrawn whenever a scene is drawn |
| Observation | Wrist-camera image plus joint state — the shape LeRobot's ecosystem expects |
| Training | One MuJoCo simulation per environment, physics on the CPU, PyTorch PPO on the GPU, no other framework |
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
├── pyproject.toml                    # deps (mujoco, numpy, gymnasium), cuda/rocm/export extras,
│                                     # train / play / list-envs entry points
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
│   │   ├── assemble.py              # loads that file, writes the configuration into the
│   │   │                            # model, render buckets, SceneConfig, RandomizationConfig
│   │   ├── fragments.py             # writes the two files the scene file includes
│   │   ├── render.py                # wrist-camera rendering with bucket culling
│   │   ├── material.py              # the RGB role a textured surface reads its colour from
│   │   ├── so101/                   # Menagerie SO-101: MJCF + STL + LICENSE (Apache-2.0),
│   │   │                            # the fragment the scene includes, and the arm's names
│   │   │                            # and HOME pose in __init__.py
│   │   ├── ground/                  # the ground the scene stands on: ten photographic
│   │   │                            # styles, its size and its materials
│   │   └── trash/                   # the trash can the cube goes into: the designs,
│   │                                # its size and its material
│   ├── tasks/
│   │   ├── __init__.py               # task registry: task_ids(), make_env()
│   │   └── pick_cube.py              # tuned constants + PickCubeEnv: model, step loop,
│   │                                # randomization, rewards and terminations
│   ├── rl/
│   │   ├── normalizer.py             # running observation statistics
│   │   ├── vision.py                 # spatial-softmax CNN encoder
│   │   ├── policy.py                 # actor and critic
│   │   ├── ppo.py                    # rollout buffer, GAE, clipped update
│   │   ├── runner.py                 # training loop, CSV log, checkpoints
│   │   └── export.py                 # ONNX export of the actor
│   ├── cli/                          # train, play, list-envs
└── tests/                            # CPU invariants: task, model, scene assembly
```

## 3. Module layering and dependency direction

Dependencies point one way: `cli` → `rl` → `tasks` → `scene` → `mujoco`.

- `scene/` owns the model: `pick_cube.xml` describes the scene, `assemble.py` loads it and writes the configuration into the compiled model, `render.py` draws the wrist camera, and each scene part (`so101/`, `ground/`, `trash/`) carries its own parameters.
- `tasks/` owns the MDP: `PickCubeEnv` owns the model, the physics, the camera and the episode loop, and holds its own rewards, terminations and randomization as methods — there is no separate reward module, so a reward cannot drift away from the task that uses it.
- `tests/` depends on `tasks` and `scene` only, and needs no GPU.
- Nothing in `src/walkbaby/` imports LeRobot. The ONNX file and the observation/action contract are the only interface to the deployment side.

## 4. Shared versus per-embodiment differences

| Item | `arm_only` (implemented) | `lekiwi` (designed) |
| --- | --- | --- |
| Arm subtree | The six `robotstudio_so101` joints, same sites and collision geoms | Same |
| Base | None; the arm base is bolted to the floor | Three omni wheels + chassis body |
| Action dimension | 6 (5 arm joints + gripper) | 9 (arm 6 + base velocity 3) |
| Camera observations | wrist | wrist |
| Actuators | 6 STS3215 | 6 STS3215 + base velocity actuators |

The observation is split by role rather than by embodiment: the actor gets 18 numbers (joint position relative to HOME, joint velocity, previous action) and the wrist image; the critic gets the same 18 numbers plus the cube's position relative to the arm base. When `lekiwi` is added, the base command goes into its own slot in both vectors rather than being dropped, so one task definition serves both embodiments.

## 5. Configuration and test conventions

### 5.1 Configuration

| Variable | Purpose | Required |
| --- | --- | --- |
| `MUJOCO_GL` | GL backend for the wrist camera: `glfw` on Windows, `egl` or `osmesa` on Linux | Yes, wherever rendering is used |
| `CUDA_VISIBLE_DEVICES` | Selecting the training GPU | No |
| `KUBECONFIG` | Path to the cluster config used for GPU job submission | Only for cluster training |

No second variable is introduced for a concern an existing one already covers. Secrets enter through Kubernetes Secrets, never through image layers or committed files. Training logs are local CSV files; no experiment tracker is configured.

### 5.2 Tests

`uv run --extra <cuda|rocm> --with pytest pytest tests/` runs on CPU and locks these invariants:

- The control rate is exactly 30 Hz (`1/240` s × 8) and the episode is 300 steps.
- The actor's observation does not change when the cube moves; the critic's does.
- Every reward weight is positive, and every weighted penalty is ≤ 0.
- Fingertip friction is written as an absolute value, so it cannot drift across resets.
- Every solver option is set explicitly, since `MjSpec.attach` keeps the parent's.
- Joints and actuators are addressed by name; the arm's visual geoms are spread over the render buckets so culling can work.
- Joint limits, the HOME pose and the fingertip clearance of the arm model.
- All ten ground styles are compiled in and can be switched in place, and the ground is large enough for the whole scene.
- The cube size, the trash can size and the robot colour reach the compiled model.

### 5.3 Invariants

- Joint names follow LeRobot naming (`shoulder_pan`, …), so the simulated and real joint dictionaries align directly; observations, actions and rewards select joints by name.
- Observation normalization is on, and the only export path is `rl/export.py`, which bakes the normalizer and the `/255` image scaling into the ONNX graph.
- The policy gets no action low-pass filter; training and deployment must match.
- Domain randomization must not accumulate, and a reset never draws a new scene.
- A step never resets; the caller calls `reset()` when an episode ends.
- The actor never sees the cube pose; only the critic does.
- On every run, every `reward/<penalty>` column in `logs/<experiment>/progress.csv` is ≤ 0.

## 6. First-release scenario

One thread links entry point, data and result:

1. `uv sync --extra rocm` creates the environment (or `--extra cuda` on an NVIDIA machine).
2. `uv run --extra rocm --with pytest pytest tests/` passes the CPU invariants.
3. `uv run --extra rocm train WalkBaby-PickCube-ArmOnly --max-iterations 5 --num-steps 8` smoke-tests shapes, NaN and reward signs locally.
4. `uv run --extra rocm train WalkBaby-PickCube-ArmOnly` trains; metrics land in `logs/walkbaby_pick_cube/progress.csv`, checkpoints next to it.
5. `uv run --extra rocm play WalkBaby-PickCube-ArmOnly --checkpoint logs/walkbaby_pick_cube/model_XXXX.pt` replays the policy and writes the wrist frames as PNGs.
6. `uv run --extra rocm --extra export train WalkBaby-PickCube-ArmOnly --checkpoint model_XXXX.pt --max-iterations 0 --export-onnx policy.onnx` writes the deployment artifact with the normalizer baked in.
7. Cluster training on a GPU node through the container image: copy `k8s.example.yaml` to the untracked `k8s.yaml`, edit namespace, image and scheduling, then `kubectl apply -f k8s.yaml`.

## 7. Open items

| ID | Question | Blocks | Recommendation |
| --- | --- | --- | --- |
| D1 | Cluster access for GPU training | Steps 4–6 | The Job manifest is in the repository; the local copy needs the namespace, image, log PVC and node affinity of the target cluster |
| D2 | Real arm model: SO-ARM100 or SO-ARM101 | Calibration of the arm zero and direction | Assume SO-101; Menagerie `robotstudio_so101` is the SO-101 model and matches LeRobot's `so101_follower` naming. Confirm against the physical kit |
| D3 | Target object and its placement | Task design | Settled: a 30 mm target cube on the floor, placed into the trash can beside it. See [Task Design §3](task-design/pick-cube.md) |
| D4 | Whether the first release ships `arm_only` only | Milestone order | Yes: `arm_only` is the only implemented embodiment |
| D8 | Camera resolution and encoder for the policy | Observation configuration | Settled: the wrist camera at 128×96, average-pooled to 64×48 in front of a two-layer CNN with a spatial softmax. See [Task Design §4](task-design/pick-cube.md) |
| D9 | Trash can size and position | Scene and the `place` reward | LeRobot's proportions (inner 90 mm, rim 35 mm) work for a 30 mm cube; keep the trash can fixed in the first release |
| D10 | The cube's real mass and material | Grasp force and DR ranges | Measure before training |
| D11 | Re-run the scripted pick-and-place on the migrated stack | [Task Design §3.3](task-design/pick-cube.md) | The measurements were taken on the pre-migration environment; the scene, the control rate and the contact sensors are unchanged, but the replay has not been repeated |
