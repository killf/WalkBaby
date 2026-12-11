# Training and Deployment

This document covers WalkBaby's runtime environments, dependency versions, container image, cluster training, commands and the real-robot interface. Task definition: [Task Design / Pick the Cube and Place It in the Box](../task-design/pick-cube.md). Directory and module layout: [Project Structure](../project-structure.md).

Annotation convention: **[confirmed]** backed by code, a file or a measurement; **[proposed]** this round's recommendation; **[open]** blocks implementation.

## 1. Runtime environments

### 1.1 Confirmed facts

| Item | Fact | Consequence |
| --- | --- | --- |
| Training stack | Plain MuJoCo (one simulation per environment) + PyTorch; PPO is implemented in this repository | No GPU physics backend is needed, and no training framework is pinned |
| Development machine | Windows, Python 3.12, uv, AMD Radeon 8060S (gfx1151) | Trains locally: physics on the CPU, the policy network on the AMD GPU through ROCm torch |
| Local throughput | **[open]** The batch physics is gone: there is one environment, and the rollout's batch axis is time (`--num-steps`, default 512). The throughput has to be re-measured | The wall-clock cost of a rollout is now dominated by the per-step simulation and rendering, not by the batch size |
| Network update | **[open]** The update cost was measured on the batched stack; it has to be re-measured on the single environment | MIOpen's dense-convolution backward pass is pathologically slow on gfx1151; see [Task Design §4](../task-design/pick-cube.md) |
| Rendering | `MUJOCO_GL=glfw` on Windows (the only backend the wheels ship there), `egl` or `osmesa` on Linux | The camera observation needs a GL context; `render=False` skips it for CPU-only tests |
| NVIDIA machines | The `cuda` extra installs the cu128 torch build | Cluster training works the same way; nothing in the task code is vendor-specific |

### 1.2 Division of work

**[confirmed]** The development machine does everything: model validation, CPU invariants, smoke tests, full training runs, replay and ONNX export. The cluster is an option for longer runs, not a requirement.

## 2. Dependencies and versions

**[confirmed]** The runtime dependencies are `mujoco`, `numpy`, `opencv-python-headless` and `gymnasium`; PyTorch is an extra because its wheels are published per hardware stack. Everything else that a training framework would normally bring — the PPO implementation, the observation normalizer, the encoder, the CLI, the logger — lives in `src/walkbaby/`.

| Package | Version | Note |
| --- | --- | --- |
| `mujoco` | ≥ 4.1 | One simulation per environment, stepped at 30 Hz |
| `numpy` | ≥ 2.5 | The environment step and the observations are NumPy |
| `opencv-python-headless` | ≥ 5.1 | Writes the replay frames; headless, the cluster has no GUI |
| `gymnasium` | ≥ 1.4 | The environment API; the `mujoco` extra brings the physics |
| `torch` | 2.14.0+rocm10.2.0 (`rocm`), cu128 build (`cuda`) | From the AMD ROCm index for gfx1151, resp. the PyTorch cu128 index |
| `onnx` | ≥ 1.16.0 | Optional `export` extra, needed only to write a policy file |
| Python | ≥ 3.12, < 3.13 | |

The accelerator is an **extra**, because torch is published per hardware stack and the two stacks cannot be installed side by side: `uv sync --extra cuda` for the NVIDIA build, `uv sync --extra rocm` for the local AMD build. One `uv.lock` carries both.

`pyproject.toml` lists `torch` and the ROCm runtime packages as **direct** dependencies of the extras: uv applies `[tool.uv.sources]` index bindings to direct dependencies only, so the cu128 and AMD index bindings have to live there.

`better-actuator-models` is not a dependency; see [Task Design §2.4](../task-design/pick-cube.md).

### 2.1 Why the versions are pinned this way

- The LeRobot EnvHub environment pins `mujoco==4.0.1`; WalkBaby requires `>=4.1.0` and borrows that environment's **XML and assets only**, never its `env.py`.
- The `export` extra is separate so that a training image does not carry the exporter, and a deployment image does not need PyTorch.

## 3. Container image

**[confirmed]** `Dockerfile` builds from `nvidia/cuda:12.9.1-base-ubuntu24.04`:

| Aspect | Setting | Reason |
| --- | --- | --- |
| Base image | `nvidia/cuda:12.9.1-base-ubuntu24.04` | The CUDA runtime ships in the pip wheels; the base only needs the driver-side libraries |
| Package manager | `uv` 0.12.10 as a static binary | Matches the local toolchain; `uv sync --frozen --extra cuda` reproduces the lock exactly |
| Python | `UV_PYTHON=3.12` | Same range as `requires-python` |
| Environment | `UV_PROJECT_ENVIRONMENT=/app/.venv` | Predictable path for the entrypoint |
| Rendering | `MUJOCO_GL=egl`, `MUJOCO_EGL_DEVICE_ID=0` | Headless GPU rendering for the wrist camera |
| GPU access | `NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics` | Needed for EGL |
| Layers | BuildKit cache mount for `uv`, dependencies synced before the source is copied | Source edits do not invalidate the dependency layer |
| User | Non-root, uid 1000 | Matches the volume permissions on cluster nodes |
| Entrypoint | `uv run --frozen --no-sync` | Never re-resolves dependencies at run time |
| Command | `list-envs` | A cheap health check that the task registry loads |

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
| Args | `train WalkBaby-PickCube-ArmOnly --max-iterations 3000` | The CLI flags of §5 |
| GPU | `nvidia.com/gpu: "1"` in both `requests` and `limits` | The virtual node requires equal values |
| Resources | 4 CPU / 8Gi / 20Gi ephemeral, requests equal to limits | The platform sizes and bills the instance from the requests |
| Logs | A `walkbaby-logs` PVC mounted at `/app/logs` | Checkpoints and `progress.csv` survive the pod |
| Restart policy | `Never`, with `backoffLimit: 0` | A failed training run is inspected, not silently retried |

**[open]** The training image has never been pushed — there are no push credentials for the registry yet — so `image:` still reads `walkbaby:latest`.

## 5. Commands

| Command | Purpose |
| --- | --- |
| `uv sync --extra rocm` | Create the environment with the AMD build |
| `uv sync --extra cuda` | Same, with the NVIDIA build |
| `uv sync --extra rocm --extra export` | Adds `onnx` for the export step |
| `uv run --extra rocm list-envs` | Print the registered task ids |
| `uv run --extra rocm --with pytest pytest tests/` | CPU invariants: task, model, scene assembly |
| `uv run --extra rocm train <TASK> --max-iterations 5 --num-steps 8` | Smoke test: shapes, NaN, reward terms computable |
| `uv run --extra rocm train <TASK>` | Full training |
| `uv run --extra rocm train <TASK> --dr` | Same, with the domain randomization of [Task Design §9](../task-design/pick-cube.md) switched on |
| `uv run --extra rocm train <TASK> --checkpoint model_XXXX.pt --resume` | Resume from a checkpoint |
| `uv run --extra rocm play <TASK> --checkpoint logs/walkbaby_pick_cube/model_XXXX.pt` | Replay a trained policy and write the wrist frames as PNGs |
| `uv run --extra rocm --extra export train <TASK> --checkpoint model_XXXX.pt --max-iterations 0 --export-onnx policy.onnx` | Export the actor of a checkpoint to ONNX, normalizer baked in |

`uv run` re-syncs the environment, so it has to repeat the extra: without it the accelerator build is uninstalled and replaced by a CPU-only torch.

Task id for the first release: `WalkBaby-PickCube-ArmOnly`. `WalkBaby-PickCube-LeKiwi` is designed, not registered.

Training writes `logs/walkbaby_pick_cube/progress.csv` and `model_<iteration>.pt` next to it; nothing is sent anywhere. Export is explicit: a checkpoint does **not** get a sibling ONNX file on its own, and a hand-converted checkpoint would lose the normalizer.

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

**[confirmed]** The exported ONNX graph takes exactly two inputs and emits one output:

| Tensor | Shape | Content |
| --- | --- | --- |
| `state` | (batch, 18) | Joint position relative to HOME (6), joint velocity (6), **previous action** (6) |
| `image` | (batch, 128, 96, 3) | Wrist camera, raw `[0, 255]` |
| `action` | (batch, 6) | The policy output `a`; the joint target is `HOME + 0.5 · a` |

Three consequences for the adapter: the previous action is the previous **commanded** `a`, not the measured joint position; the image is neither scaled nor normalized on the deployment side, because both live inside the graph; and the `HOME + 0.5 · a` mapping must be applied before `send_action`.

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
| Training produces NaN | The `nan` termination catches it and the cause is counted in `progress.csv`; resume from the previous checkpoint |
| A penalty term goes positive | The reward sign convention is broken ([Task Design §2.5](../task-design/pick-cube.md)); stop and fix the task's reward methods, do not tune weights |
| A run "fails" | Evaluate the actual checkpoint with `play` and look at the frames before changing rewards |
| Export | Explicit, with `--export-onnx`; never hand-convert a checkpoint, because the normalizer would be lost and the deployed observations would go unnormalized |
| Image build fails on the cluster | Compare the cluster's driver version against the image's CUDA base before changing the base image |

## 8. Open items

| ID | Question | Blocks | Recommendation |
| --- | --- | --- | --- |
| D1 | Cluster access and a pushed image | §3, §4 | The Job manifest is in the repository; only the local manifest copy and a pushed image are missing |
| D5 | How the base is driven in simulation | The `lekiwi` embodiment | Velocity-type actuators with the same kinematics constants as §6.3; no physical omni-wheel model (many contacts, hard to calibrate) |
| D7 | Whether the base needs its own policy or a high-level command | The `lekiwi` embodiment | Keep the first release's base under high-level velocity commands from the arm policy, not a separate locomotion policy |
| D12 | Numerical check of the exported graph | §6.2 | The ONNX structure and its initializers are verified; comparing its output against the PyTorch actor needs `onnxruntime`, which is not a dependency yet |
