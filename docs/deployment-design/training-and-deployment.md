# Training and Deployment

This document covers WalkBaby's runtime environments, dependency versions, container image, cluster training, commands and the real-robot interface. Task definition: [Task Design / Pick the Cube and Place It in the Box](../task-design/pick-cube.md). Directory and module layout: [Project Structure](../project-structure.md).

Annotation convention: **[confirmed]** backed by code, a file or a measurement; **[proposed]** this round's recommendation; **[open]** blocks implementation.

## 1. Runtime environments

### 1.1 Confirmed facts

| Item | Fact | Consequence |
| --- | --- | --- |
| Training stack | Plain MuJoCo (one simulation per environment) + LeRobot's own RL stack: SAC, the Gaussian actor and the replay buffer | No GPU physics backend is needed, and the algorithm is not ours to maintain |
| Development machine | Linux, Python 3.12, uv, one NVIDIA GPU | Trains locally: physics on the CPU, the policy network on the GPU through the cu128 torch build |
| Local throughput | **[open]** The batch physics is gone: there is one environment, and the rollout's batch axis is time (`--steps`, default 100000). The throughput has to be re-measured | The wall-clock cost of a rollout is now dominated by the per-step simulation and rendering, not by the batch size |
| Network update | **[open]** The update cost was measured on the batched stack; it has to be re-measured on the single environment | The convolution backward pass is the cost; see [Task Design §4](../task-design/pick-cube.md) |
| Rendering | `MUJOCO_GL=glfw` on Windows (the only backend the wheels ship there), `egl` or `osmesa` on Linux | The camera observation needs a GL context; `render=False` skips it for CPU-only tests |
| NVIDIA machines | The `cuda` extra installs the cu128 torch build | Cluster training works the same way; nothing in the task code is vendor-specific |

### 1.2 Division of work

**[confirmed]** The development machine does everything: model validation, the smoke test, full training runs, replay and ONNX export. The cluster is an option for longer runs, not a requirement.

## 2. Dependencies and versions

**[confirmed]** The runtime dependencies are `mujoco`, `numpy` and `gymnasium`; PyTorch is an extra because its wheels are published per hardware stack. What a training framework would normally bring — the SAC algorithm, the Gaussian actor, the replay buffer — comes from `lerobot.rl`; what is ours is the sub-task split, the CLIP text encoder, the scene's Gymnasium glue and the logger, all in `src/walkbaby/train.py`.

| Package | Version | Note |
| --- | --- | --- |
| `mujoco` | ≥ 4.1 | One simulation per environment, stepped at 30 Hz |
| `numpy` | ≥ 2.5 | The environment step and the observations are NumPy |
| `gymnasium` | ≥ 1.4 | The environment API; the `mujoco` extra brings the physics |
| `torch` | cu128 build (`cuda` extra) | From the PyTorch cu128 index |
| `lerobot` | 0.7.1 | Optional `lerobot` extra: LeRobot's own RL stack (SAC, the Gaussian actor, the replay buffer) |
| `transformers` | ≥ 5.22.0 | Optional `lerobot` extra: the CLIP text encoder the sub-task instruction is encoded with |
| `onnx` | ≥ 1.16.0 | Optional `export` extra, needed only to write a policy file |
| Python | ≥ 3.12, < 3.13 | |

The accelerator is an **extra**, because torch is published per hardware stack and only the training needs it: `uv sync --extra cuda` installs the cu128 build. The `lerobot` extra adds LeRobot's RL stack on top of it.

`pyproject.toml` lists `torch` and `torchvision` as **direct** dependencies of the `cuda` extra: uv applies `[tool.uv.sources]` index bindings to direct dependencies only, so the cu128 index binding has to live there.

`better-actuator-models` is not a dependency; see [Task Design §2.4](../task-design/pick-cube.md).

### 2.1 Why the versions are pinned this way

- The LeRobot EnvHub environment pins `mujoco==4.0.1`; WalkBaby requires `>=4.1.0` and borrows that environment's **XML and assets only**, never its `env.py`.
- The `export` extra is separate so that a training image does not carry the exporter, and a deployment image does not need PyTorch.

## 3. Container image

**[confirmed]** `Dockerfile` builds from `nvidia/cuda:12.9.1-base-ubuntu24.04`:

| Aspect | Setting | Reason |
| --- | --- | --- |
| Base image | `nvidia/cuda:12.9.1-base-ubuntu24.04` | The CUDA runtime ships in the pip wheels; the base only needs the driver-side libraries |
| Python | The base image's own `python3` (3.12) | Same range as `requires-python`; no second Python is downloaded |
| Environment | A virtualenv at `/app/.venv`, on `PATH` | The system Python is externally managed, so pip needs a venv to install into |
| Dependencies | `pip install` — torch and torchvision from the cu128 index, the rest from PyPI | The same wheels `uv sync --extra cuda` installs locally |
| Rendering | `MUJOCO_GL=egl`, `MUJOCO_EGL_DEVICE_ID=0` | Headless GPU rendering for the wrist camera |
| GPU access | `NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics` | Needed for EGL |
| User | Non-root, uid 1000 | Matches the volume permissions on cluster nodes |
| Entrypoint | `python -m walkbaby.train` | The image's job is to run the trainer; the arguments follow |
| Command | `--help` | A cheap health check that the training module loads |

The image no longer resolves through `uv.lock`: pip reads `pyproject.toml` at build
time, so the image pins no versions beyond the ranges in it. The cluster runs
whatever the image was built from, so the image is the unit of reproducibility —
build it once and push it.

**Unverified**: the image has not been built or run since the migration away from the previous training stack.

## 4. Cluster training

**[confirmed]** Training can run as a Kubernetes Job on a managed GPU node. `k8s.example.yaml` is committed; `k8s.yaml` is the local copy that git does not track (`.gitignore` lists `/k8s.yaml`), and only its namespace, image and scheduling differ.

```bash
cp k8s.example.yaml k8s.yaml   # untracked
# edit namespace, image, node selector and the log PVC
kubectl --kubeconfig "$KUBECONFIG" apply -f k8s.yaml
```

The manifest is the single source of truth; there is no submit script and no templating.

| Item | Value | Reason |
| --- | --- | --- |
| Args | `train --out /app/logs/rl` | The commands of §5; the image's entrypoint already is `python -m walkbaby.train` |
| GPU | `nvidia.com/gpu: "1"` in both `requests` and `limits` | The virtual node requires equal values |
| Resources | 4 CPU / 8Gi / 20Gi ephemeral, requests equal to limits | The platform sizes and bills the instance from the requests |
| Logs | A `walkbaby-logs` PVC mounted at `/app/logs` | Checkpoints and `progress.csv` survive the pod |
| Restart policy | `Never`, with `backoffLimit: 0` | A failed training run is inspected, not silently retried |

**[open]** The training image has never been pushed — there are no push credentials for the registry yet — so `image:` still reads `walkbaby:latest`.

## 5. Commands

| Command | Purpose |
| --- | --- |
| `uv sync --extra cuda --extra lerobot` | Create the environment: physics, the cu128 torch build and LeRobot's RL stack |
| `uv sync --extra cuda --extra lerobot --extra export` | Adds `onnx` for the export step |
| `uv run --extra cuda --extra lerobot --with pytest pytest tests/ -q` | The smoke test: the scene, the task, the policy, the log |
| `MUJOCO_GL=egl uv run --extra cuda --extra lerobot python -m walkbaby.train train --steps 60 --device cpu` | Smoke test: shapes, NaN, reward terms computable |
| `uv run --extra cuda --extra lerobot python -m walkbaby.train train --out logs/rl` | Full training: one policy through all four stages |
| `uv run --extra cuda --extra lerobot python -m walkbaby.train play --out logs/rl` | Replay the trained policy and count how many stages it finishes |

`uv run` re-syncs the environment, so it has to repeat the extra: without it the accelerator build is uninstalled and replaced by a CPU-only torch.

The environment's id is the gym id `gym_walkbaby/pick_cube`; the training module
builds it through LeRobot's `EnvConfig`, so the id is written down once, in
`src/walkbaby/tasks/pick_cube.py`.

Training writes `logs/rl/progress.csv` and the policy
(`model.safetensors` plus `config.json`) next to it; nothing is sent anywhere.
Export is not implemented yet: when it is, it has to be explicit, and the
normalizer must be baked into the graph.

## 6. Real-robot interface

This round fixes the interface only; the runtime is not implemented.

### 6.1 Existing interfaces

**[confirmed]** LeRobot's `so_follower` driver covers SO-101; LeRobot's `lekiwi` driver covers the chassis:

| Item | Content |
| --- | --- |
| Arm observation and action | Six joint positions; gripper normalized to 0–100, the rest in angles |
| Base observation and action | `x.vel`, `y.vel`, `theta.vel` in m/s and deg/s |
| Cameras | `front` 640×480, `wrist` 480×640 |
| Control loop ceiling | 30 Hz |
| Watchdog | Stops if no command arrives within 500 ms |

### 6.2 The observation and action contract

**[confirmed]** The policy takes exactly three inputs and emits one output:

| Tensor | Shape | Content |
| --- | --- | --- |
| `state` | (batch, 24) | Joint position relative to HOME (6), joint velocity (6), **previous action** (6), **end-effector pose** (6) |
| `image` | (batch, 128, 96, 3) | Wrist camera, raw `[0, 255]` |
| `instruction` | (batch, 512) | The CLIP text embedding of the sub-task's prompt |
| `action` | (batch, 6) | The policy output `a`, one number per joint, each in `[-1, 1]` |

**[confirmed]** The action is **normalized per joint**, not in radians: `0` is the
joint's HOME pose, `+1` is that joint's upper limit, `-1` its lower limit. The
joint target is therefore

```
target_j = HOME_j + a_j · (limit_j − HOME_j)      for a_j ≥ 0
target_j = HOME_j + a_j · (HOME_j − limit_j)      for a_j < 0
```

clipped to the joint's limits. This is the same rule the environment applies
(`PickCubeEnv._targets`), and the deployment side must apply it before
`send_action`: the motor units the driver expects are the joint target, not
`a`.

**[confirmed]** The target is then **rate-limited to 0.05 rad per joint per
control step** from the measured position. This is not the adapter's rule, it
is the driver's: `so_follower.send_action` clamps every motor's goal to
`max_relative_target` from the present position (`ensure_safe_goal_position`),
and the environment copies that rule (`MAX_RELATIVE_TARGET`). The driver must
therefore be configured with the same value, in the units it uses:

```python
SO101FollowerConfig(max_relative_target=2.86)   # degrees, == 0.05 rad
```

If the driver is left at its default (`None`, no clamp) the arm will follow a
trajectory the policy was never trained on, and the first command after a
reset will ask for a jump the servos cannot deliver.

**[confirmed]** The end-effector pose in `state` is the pinch point's world
position (3) and the jaw closing direction (3). The deployment side computes it
from the measured joints — LeRobot ships the processor
(`forward_kinematics_joints_to_ee_observation`) — and it must match the
simulation's definition: the site `pinch_point` in the scene and the gripper
body's x axis.

**Why per joint and not one scale.** The arm's joints have 100°+ of travel and
the gripper 110°, and the task needs all of it: with a single scale of
0.5 rad everywhere the gripper stopped at 38 mm — too wide to pinch the cube —
and 7 of 12 sampled cube positions were out of the arm's reach entirely. The
gripper's travel in particular is not negotiable: it has to close onto the
cube's width, and the cube is 20 mm.

Four consequences for the adapter: the previous action is the previous
**commanded** `a`, not the measured joint position; the image is neither scaled
nor normalized on the deployment side, because both live inside the graph; the
instruction embedding is a constant of the sub-task, computed once from the same
prompt; and the per-joint mapping above must be applied before `send_action`.

**[confirmed]** The exported graph takes **three** inputs and no more: `state`,
`image` and the instruction embedding. The training run additionally carries a
privileged vector — the cube's position — that only the critic's encoder reads
(`observation.privileged`). It must not become an input of the graph: the real
robot has no idea where the cube is, and a graph that asks for it cannot run.
The actor's encoder ignores that key, so tracing the actor alone does not
produce it, but the export must assert it. The checkpoint also carries the
critic's encoder weights, which the deployed policy does not need and the
export must drop. Loading such a checkpoint therefore prints an "unexpected
key" warning for the critic's privileged branch — that is expected, not a
failure.

### 6.3 Base kinematics

The conversion constants in the driver must match the simulation: `wheel_radius=0.05`, `base_radius=0.125`, wheel mounting angles `[240, 0, 120]` minus 90°. The policy would output a body velocity command; the simulation would convert it to three wheel velocities with the same constants. Not implemented.

### 6.4 Control rate

**[confirmed]** Training and deployment both run at 30 Hz: simulation timestep 1/240 s with `decimation=8`. LeRobot's environments declare `fps: 30`, and the real driver's loop ceiling is 30 Hz, so no resampling is needed.

### 6.5 Calibration

The arm's zero pose and direction come from the real kit's calibration file; the MJCF's HOME pose and limits must be aligned with it. Otherwise the policy learns poses the real arm cannot reach. LeRobot's `lerobot-find-joint-limits` script measures the real joint limits and is the tool for this.

### 6.6 Deployment path

**[proposed]** The exported ONNX policy is wrapped in a small LeRobot-side adapter that maps the observation contract of §6.2 onto LeRobot's names and the action contract onto `send_action({"shoulder_pan.pos": …, …})`. The same adapter runs against the sim robot (`--robot.type=sim --robot.env.type=envhub`) and against the real follower, so the deployed path is exercised before hardware.

## 7. Lifecycle and failure handling

| Scenario | Behaviour |
| --- | --- |
| Smoke test fails | Do not launch a long run; fix the configuration first |
| Training produces NaN | The `nan` end condition stops the episode and shows up in `info["causes"]`; the next episode starts from a fresh scene |
| A penalty term goes positive | The reward sign convention is broken ([Task Design §2.5](../task-design/pick-cube.md)); stop and fix the task's reward methods, do not tune weights |
| A run "fails" | Evaluate the actual checkpoint with `play` before changing rewards |
| Export | Not implemented yet; when it is, the normalizer and the `/255` scaling have to be baked into the graph, and a checkpoint must never be hand-converted |
| Image build fails on the cluster | Compare the cluster's driver version against the image's CUDA base before changing the base image |

## 8. Open items

| ID | Question | Blocks | Recommendation |
| --- | --- | --- | --- |
| D1 | Cluster access and a pushed image | §3, §4 | The Job manifest is in the repository; only the local manifest copy and a pushed image are missing |
| D5 | How the base is driven in simulation | The `lekiwi` embodiment | Velocity-type actuators with the same kinematics constants as §6.3; no physical omni-wheel model (many contacts, hard to calibrate) |
| D7 | Whether the base needs its own policy or a high-level command | The `lekiwi` embodiment | Keep the first release's base under high-level velocity commands from the arm policy, not a separate locomotion policy |
| D12 | Numerical check of the exported graph | §6.2 | The ONNX structure and its initializers are verified; comparing its output against the PyTorch actor needs `onnxruntime`, which is not a dependency yet |
