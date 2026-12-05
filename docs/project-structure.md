# WalkBaby Project Structure

WalkBaby is a reinforcement-learning training repository for the LeKiwi mobile manipulator and its SO-101 follower arm. Engineering conventions follow `microduck_rl`. The training stack is **mjlab (MuJoCo Warp) + PPO**; deployment goes through **LeRobot's** robot drivers.

The `arm_only` embodiment of the first task is implemented under `src/walkbaby/` and registered as `WalkBaby-PickCube-ArmOnly`. The `lekiwi` embodiment, the ONNX export, the cluster submission and the deployment bridge are designed here but not implemented yet.

Task detail: [Task Design / Pick the Cube and Place It in the Box](task-design/pick-cube.md). Runtime, commands and robot interface: [Deployment Design / Training and Deployment](deployment-design/training-and-deployment.md).

Annotation convention: **[confirmed]** backed by code, a file or a measurement; **[proposed]** this round's recommendation, awaiting the user's decision; **[open]** blocks implementation.

## 1. Scope of the first release

### 1.1 In scope

| Item | Content |
| --- | --- |
| Embodiments | Two MJCF assemblies: `arm_only` (follower arm, base fixed on the table) and `lekiwi` (arm + three-wheel omni base). Both share one arm subtree |
| Task | Pick a 30 mm target cube off the table and place it into the box beside it, among coloured distractors |
| Observation | Image (front + wrist cameras) plus joint state — the same shape LeRobot's ecosystem expects |
| Training | mjlab 1.6.1, PPO, GPU-parallel simulation |
| Deployment | LeRobot `so101_follower` / `lekiwi` drivers, `lerobot-rollout`, policy export |
| Verification | Local model/geometry validation → GPU training → replay and success-rate statistics |

### 1.2 Out of scope

Assembly of bricks, placing the cube at a marked goal, real-robot bring-up, base navigation and SLAM. The code layout leaves room for them; the first release does not implement them.

### 1.3 Starting point and reusable assets

| Asset | Source | License | Use |
| --- | --- | --- | --- |
| WalkBaby repository | this repository | Apache-2.0 | Currently `README.md`, `LICENSE`, `.gitignore` only |
| `microduck_rl` | pollen-robotics | Apache-2.0 | Directory conventions, task registration, ONNX export, cloud submission, reward-design rules |
| **Menagerie `robotstudio_so101`** | google-deepmind/mujoco_menagerie | Apache-2.0 | **Arm MJCF for both embodiments**; joint names are identical to LeRobot's `so101_follower` |
| **LeRobot EnvHub `lerobot/so101-tabletop-mujoco`** | huggingface (HF Space) | Apache-2.0 | **Reference for scene layout, action/observation conventions and the grasp test protocol** |
| LeKiwi URDF and meshes | LeKiwi repository | Apache-2.0 | Geometry source for the base, wheels and cameras |
| lerobot LeKiwi driver | huggingface/lerobot | Apache-2.0 | Joint naming, base kinematics constants, real-robot interface |

### 1.4 Assets deliberately dropped

| Asset | Why it is dropped |
| --- | --- |
| `better-actuator-models` (BAM) | BAM pins `mjlab>=1.3,<1.4`, `mujoco-warp>=3.7,<3.8`, `warp-lang>=1.12,<1.13`. It cannot coexist with mjlab 1.6.1 (mujoco-warp 3.11, warp-lang 1.20). Its STS3215 identification results are reused as *parameters* instead — see [Task Design §2.4](task-design/pick-cube.md) |
| Menagerie `trs_so_arm100` | Joint names (`Rotation`, `Pitch`, …) do not match LeRobot's `so101_follower` (`shoulder_pan`, …), which would add a translation layer on the deployment bridge |

## 2. Directory tree

Two uv projects live in one repository. The root project is the **training** side (mjlab, torch, warp); `deploy/` is the **deployment** side (LeRobot, onnxruntime) and has its own lock file, because the two run on different machines and have different dependency sets.

```
WalkBaby/
├── pyproject.toml                    # training project: deps + mjlab.tasks entry point
├── uv.lock
├── Dockerfile                        # CUDA 12.8 + uv, used for cluster training
├── .dockerignore
├── AGENTS.md                         # conventions (ported from microduck_rl, adapted)
├── README.md
├── k8s.example.yaml                  # the training Job manifest; copy to the
│                                     # untracked k8s.yaml and edit it
├── docs/
│   ├── project-structure.md
│   ├── task-design/pick-cube.md
│   └── deployment-design/training-and-deployment.md
├── src/walkbaby/
│   ├── robot/
│   │   ├── so101/                    # Menagerie SO-101: MJCF + STL + LICENSE (Apache-2.0)
│   │   ├── lekiwi/                   # base MJCF + meshes generated from the LeKiwi URDF
│   │   ├── so101_constants.py        # arm EntityCfg, HOME pose, actuator cfg, joint regexes
│   │   ├── lekiwi_constants.py       # base EntityCfg, wheel kinematics constants
│   │   └── build_lekiwi_mjcf.py      # URDF -> MJCF for the base; runs at generation time only
│   ├── tasks/
│   │   ├── __init__.py               # register_mjlab_task(...) for every task id
│   │   ├── mdp.py                    # ALL custom MDP functions, grouped by task
│   │   └── pick_cube_env_cfg.py  # make_pick_cube_env_cfg(play, embodiment) + RlCfg
├── deploy/                           # deployment project (own pyproject.toml + uv.lock)
│   ├── pyproject.toml
│   └── src/walkbaby_deploy/
│       ├── policy.py                 # ONNX policy -> LeRobot observation/action contract
│       └── rollout.py                # drive the sim robot or the real follower
├── scripts/
│   ├── check_model.py                # limits, masses, fingertip clearance, forward kinematics
│   ├── submit_cluster.py             # kubectl apply the manifest named by WALKBABY_K8S_CFG
│   └── play_latest.py
└── tests/                            # CPU cfg invariants and mdp regression tests
```

## 3. Module layering and dependency direction

Dependencies point one way: `tasks` → `robot/*_constants` → `mjlab`.

- `robot/build_lekiwi_mjcf.py` runs at generation time only; the produced XML is committed, and the constants modules read XML rather than URDF.
- `tests/` depends on `tasks` and `robot` only, and needs no GPU.
- `scripts/` calls repository modules and is never imported from `src/`.
- `deploy/` never imports `src/walkbaby/`, and `src/walkbaby/` never imports LeRobot. The ONNX file and the observation/action contract are the only interface between the two sides.

## 4. Shared versus per-embodiment differences

| Item | `arm_only` | `lekiwi` |
| --- | --- | --- |
| Arm subtree | Identical: the six `robotstudio_so101` joints, same sites and collision geoms | Same |
| Base | None; the arm base is bolted to the table | Three omni wheels + chassis body |
| Action dimension | 6 (5 arm joints + gripper) | 9 (arm 6 + base velocity 3) |
| Camera observations | front + wrist | front + wrist |
| Actuators | 6 STS3215 | 6 STS3215 + base velocity actuators |

Observation layout is identical across the two embodiments: the base slot is zero-filled rather than removed, so one task definition and one training configuration serve both embodiments and the reserved input neurons never die permanently. This follows the same reasoning as `microduck_rl`'s 61-dimensional observation convention.

## 5. Configuration and test conventions

### 5.1 Configuration

| Variable | Purpose | Required |
| --- | --- | --- |
| `WANDB_API_KEY` | Training logs and checkpoint indexing | No |
| `HF_TOKEN` | Pulling checkpoints / publishing to the Hub | Only when using Hub submission |
| `CUDA_VISIBLE_DEVICES` | Selecting the training GPU | No |
| `KUBECONFIG` | Path to the cluster config used for GPU job submission | Only for cluster training |
| `WANDB_USERNAME` | wandb entity — rsl-rl reads the entity from this variable, not from `WANDB_ENTITY` | Only for wandb logging |
| `WALKBABY_K8S_CFG` | Kubeconfig of the cluster that `scripts/submit_cluster.py` talks to | Only for cluster training |

No second variable is introduced for a concern an existing one already covers. Secrets enter through Kubernetes Secrets, never through image layers or committed files.

### 5.2 Tests

`uv run --with pytest pytest tests/` runs on CPU and locks these invariants:

- Joint indices are resolved by name against the compiled model; no hard-coded numbers.
- Observation and action dimensions match the embodiment table in §4.
- Every penalty term's weighted value is ≤ 0 in the reward manager; self-negating functions take a positive weight.
- Joint limits and the HOME pose lie inside the model's `range`.
- The gripper's fingertip separation at the open limit exceeds the target object's width.

### 5.3 Invariants

- Joint names follow LeRobot naming (`shoulder_pan`, …), so the simulated and real joint dictionaries align directly; observations, actions and rewards select joints by name.
- Observation normalization is on, and the only export path is the runner's checkpoint save, which bakes the normalizer into the ONNX graph.
- The policy gets no action low-pass filter; training and deployment must match.
- Domain randomization must not accumulate across resets.
- Every training run checks that each penalty term's weighted value is ≤ 0 in wandb.

## 6. First-release scenario

One thread links entry point, data and result:

1. `uv run python -m walkbaby.robot.build_lekiwi_mjcf` generates the base MJCF from the LeKiwi URDF.
2. `uv run scripts/check_model.py` validates limits, masses, fingertip clearance and forward kinematics, and prints a report.
3. `uv run --with pytest pytest tests/` passes the CPU configuration tests.
4. `uv run train WalkBaby-PickCube-ArmOnly --env.scene.num-envs 4 --agent.max_iterations 2` smoke-tests shapes and NaN locally.
5. Cluster training on a GPU virtual node through the container image: copy `k8s.example.yaml` to the untracked `k8s.yaml`, edit the namespace, image and wandb key, then `uv run scripts/submit_cluster.py`.
6. `uv run play <TASK> --wandb-run-path <...>` replays. There is no separate export step: `ManipulationOnPolicyRunner.save()` writes a sibling `<run>.onnx` next to every checkpoint, with the observation normalizer baked in and the joint/action metadata attached.
7. `WalkBaby-PickCube-LeKiwi` reuses the same task definition with the base embodiment and its own base action term.

## 7. Open items

| ID | Question | Blocks | Recommendation |
| --- | --- | --- | --- |
| D1 | Cluster access for GPU training | Steps 4–6 | The Job manifest and the submit script are in the repository; the local copy needs the namespace, image, log PVC and node affinity of the target cluster |
| D2 | Real arm model: SO-ARM100 or SO-ARM101 | Calibration of the arm zero and direction | Assume SO-101; Menagerie `robotstudio_so101` is the SO-101 model and matches LeRobot's `so101_follower` naming. Confirm against the physical kit |
| D3 | Target object and its placement | Task design | Settled: a 30 mm target cube on the table, placed into the box beside it. See [Task Design §3](task-design/pick-cube.md) |
| D4 | Whether the first release ships `arm_only` only | Milestone order | Build both models and configurations from the start, but train `arm_only` first |
| D8 | Camera resolution and frame rate for the policy | Observation configuration | Settled for the first version: 128×128 at 30 Hz for both cameras, read by mjlab's `SpatialSoftmaxCNNModel`. A 30 mm cube spans ~6 % of the frame height at 128 px and ~4 px at 64 px, so going lower loses the colour cue, while 480×640 would multiply the render cost of every environment |
| D9 | Box size and position | Scene and the `place` reward | LeRobot's proportions (inner 90 mm, rim 35 mm) work for a 30 mm cube; keep the box fixed in the first release |
| D10 | The cube's real mass and material | Grasp force and DR ranges | Measure before training |
