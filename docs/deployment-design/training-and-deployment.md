# Training and Deployment

This document covers WalkBaby's runtime environments, dependency versions, container image, cluster training, commands and the real-robot interface. Task definition: [Task Design / Pick the Cube and Place It in the Box](../task-design/pick-cube.md). Directory and module layout: [Project Structure](../project-structure.md).

Annotation convention: **[confirmed]** backed by code, a file or a measurement; **[proposed]** this round's recommendation; **[open]** blocks implementation.

## 1. Runtime environments

### 1.1 Confirmed facts

| Item | Fact | Consequence |
| --- | --- | --- |
| Development machine | Python 3.12, uv, Docker, no CUDA device | Cannot train locally |
| Warp acceleration | NVIDIA Warp's GPU backend supports CUDA GPUs only (Warp compatibility matrix) | mjlab training requires an NVIDIA GPU |
| Local training | No CUDA device, and the alternatives do not close the gap: MJX-JAX needs ROCm on Linux, and Genesis rigid bodies are not differentiable | Training runs on cluster GPUs only |
| Local verification | **[confirmed]** The task builds and steps locally with Warp's CPU backend | Config errors, shapes, NaNs and reward signs are caught before any cluster time is spent |
| Training target | Single NVIDIA A10 (24 GB) class GPU | 4096 parallel environments at 30 Hz is the working point |
| Local role | Model generation and validation, CPU configuration tests, small-scale smoke tests, export verification | Kept separate from training |

### 1.2 Division of work

**[proposed]** The development machine does four things: generate and validate the model, run CPU configuration tests, smoke-test a handful of environments, and verify the exported policy. Training runs on cluster GPUs through the container image.

## 2. Dependencies and versions

**[confirmed]** `uv.lock` resolves 153 packages. The pinned combination is a single generation and is not mixed with any other:

| Package | Locked version | Note |
| --- | --- | --- |
| `mjlab` | 1.6.1 | Latest PyPI release; includes `tasks/manipulation` (`lift_cube_env_cfg.py`, `rl/runner.py`) and the built-in DC motor actuator |
| `mujoco` | 3.11.0 | |
| `mujoco-warp` | 3.11.0 | |
| `warp-lang` | 1.20.0 | From `pypi.nvidia.com`, so the wheel ships the CUDA 12 runtime build |
| `torch` | 2.11.0+cu128 | From the PyTorch cu128 index |
| `rsl-rl-lib` | 5.4.2 | PPO implementation used by mjlab |
| `numpy` | 2.5.5 | |
| `tyro` | 1.0.17 | mjlab's CLI |
| `viser` | 1.1.1 | mjlab's viewer |
| Python | >= 3.12, < 3.13 | |

`pyproject.toml` declares `mjlab[cu128]==1.6.1` with `torch` and `warp-lang` as **direct** dependencies: uv applies `[tool.uv.sources]` index bindings to direct dependencies only, so the cu128 and NVIDIA index bindings have to live there.

`better-actuator-models` is not a dependency; see [Task Design §2.4](../task-design/pick-cube.md).

### 2.1 Why the versions are pinned this way

- mjlab 1.6.1 and mjlab 1.3.0 are not interchangeable: 1.6.1's `joint_velocity_hinge_penalty` returns `(excess**2).sum(dim=-1)`, which is ≥ 0 despite its docstring, so its weight has to be negative. See [Task Design §2.5](../task-design/pick-cube.md).
- The LeRobot EnvHub environment pins `mujoco==4.0.1`, which cannot coexist with mjlab 1.6.1's `mujoco 3.11.0` in one environment. WalkBaby therefore borrows that environment's **XML and assets only**, never its `env.py`.
- Warp's PyPI wheel is a CUDA 13 build; the NVIDIA index provides the CUDA 12 build, which works with driver 525 and later.

## 3. Container image

**[confirmed]** `Dockerfile` builds from `nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04`:

| Aspect | Setting | Reason |
| --- | --- | --- |
| Base image | `nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04` | Matches the cu128 torch wheels |
| Package manager | `uv` 0.12.10 as a static binary | Matches the local toolchain; `uv sync --frozen` reproduces the lock exactly |
| Python | `UV_PYTHON=3.12` | Same range as `requires-python` |
| Environment | `UV_PROJECT_ENVIRONMENT=/app/.venv` | Predictable path for the entrypoint |
| Rendering | `MUJOCO_GL=egl` | Headless GPU rendering for the cameras |
| GPU access | `NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics` | Needed for EGL |
| Layers | BuildKit cache mount for `uv`, dependencies synced before the source is copied | Source edits do not invalidate the dependency layer |
| User | Non-root, uid 1000 | Matches the volume permissions on cluster nodes |
| Entrypoint | `uv run --frozen --no-sync` | Never re-resolves dependencies at run time |
| Command | `list-envs` | A cheap health check that the task registry loads |

**Unverified**: `docker build --check` has not completed (the CUDA base image pull is slow), and no image has been built on a machine with an NVIDIA GPU yet. The build and a container smoke test must be re-run on the cluster.

## 4. Cluster training

**[confirmed]** Training runs as a Kubernetes Job on a managed GPU virtual node. `k8s.example.yaml` is committed; `k8s.yaml` is the local copy that git does not track (`.gitignore` lists `/k8s.yaml`), and only its namespace, image and wandb key differ. `WALKBABY_K8S_CFG` names the cluster kubeconfig.

```bash
cp k8s.example.yaml k8s.yaml   # untracked
# edit namespace, image and the wandb key
uv run scripts/submit_cluster.py --dry-run
uv run scripts/submit_cluster.py
```

`scripts/submit_cluster.py` applies `k8s.yaml` with `kubectl --kubeconfig $WALKBABY_K8S_CFG apply` (`--dry-run=client` with `--dry-run`). It does no templating: the manifest is the single source of truth.

| Item | Value | Reason |
| --- | --- | --- |
| GPU | 1 × NVIDIA A10, `nvidia.com/gpu: "1"` in both `requests` and `limits` | The virtual node requires equal values; the pool's other GPU type (L4) is not a training card |
| Instance family | The preferred-instance-family label, filled in `k8s.yaml` | The A10 lives in one family; one card normalizes to a fixed CPU/memory shape |
| Driver | The node's driver exposes CUDA 12.8 | The image must not need a newer runtime |
| Placement | A virtual-node `nodeSelector` plus its `NoSchedule` toleration; `k8s.yaml` also pins the zone that offers the GPU family | The cluster's regular node has no GPU, so the Job runs on a virtual node |
| Image pull | A docker-registry pull secret on the pod | A virtual node has no node-level registry credentials |
| Resources | 26 CPU / 112Gi / 60Gi ephemeral, requests equal to limits | The platform sizes and bills the instance from the requests |
| Restart policy | `Never`, with `backoffLimit: 0` | A failed training run is inspected, not silently retried |
| wandb | `WANDB_API_KEY` as a pod environment variable, filled in `k8s.yaml` | The file is untracked, so the key stays out of the repository |

**[confirmed]** A throwaway probe Job (2026-12-05) scheduled onto a virtual GPU node, pulled its image through the pod's pull secret, and `nvidia-smi` reported an A10 with CUDA 12.8 and 23028 MiB. A torch build for CUDA 13.2 fails on that driver, so the training image has to stay on a CUDA 12.8 runtime. The probe Job and its PVC were deleted afterwards.

**[open]** The training image has never been pushed — there are no push credentials for the registry yet — so `image:` still reads `walkbaby:latest`. The Job mounts no volume, so checkpoints and the exported ONNX disappear when the pod exits.

## 5. Commands

| Command | Purpose |
| --- | --- |
| `uv sync --frozen --no-dev` | Create the environment exactly as locked |
| `uv run python -m walkbaby.robot.build_lekiwi_mjcf` | Generate the base MJCF from the LeKiwi URDF |
| `uv run scripts/check_model.py` | Validate limits, masses, fingertip clearance and forward kinematics |
| `uv run --with pytest pytest tests/` | CPU configuration invariants and mdp regression tests |
| `uv run train <TASK> --env.scene.num-envs 4 --agent.max_iterations 2` | Local smoke test: shapes, NaN, reward terms computable |
| `uv run train <TASK> --env.scene.num-envs 4096` | Full training on a CUDA machine |
| `uv run scripts/submit_cluster.py` | `kubectl apply -f k8s.yaml` against the cluster named by `WALKBABY_K8S_CFG` |
| `uv run play <TASK> --wandb-run-path <entity/project/run_id>` | Replay a trained policy |
| — | No separate export command: `ManipulationOnPolicyRunner.save()` writes `<run>.onnx` next to every checkpoint, with the observation normalizer baked in and the joint/action metadata attached |
| `uv run train <TASK> --agent.load-checkpoint model_XXXX.pt --agent.resume True` | Resume from a checkpoint |

Task ids for the first release: `WalkBaby-PickCube-ArmOnly` and `WalkBaby-PickCube-LeKiwi`.

The local smoke test runs a handful of environments; CPU Warp is enough for shape and numerical checks, never for training.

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

### 6.2 Base kinematics

The conversion constants in the driver must match the simulation: `wheel_radius=0.05`, `base_radius=0.125`, wheel mounting angles `[240, 0, 120]` minus 90°. The policy outputs a body velocity command; the simulation converts it to three wheel velocities with the same constants.

### 6.3 Control rate

**[confirmed]** Training and deployment both run at 30 Hz: simulation timestep 1/240 s with `decimation=8`. LeRobot's environments declare `fps: 30`, and the real driver's loop ceiling is 30 Hz, so no resampling is needed and no retraining is required for a rate change.

### 6.4 Calibration

The arm's zero pose and direction come from the real kit's calibration file; the MJCF's HOME pose and limits must be aligned with it. Otherwise the policy learns poses the real arm cannot reach. LeRobot's `lerobot-find-joint-limits` script measures the real joint limits and is the tool for this.

### 6.5 Deployment path

**[proposed]** The exported ONNX policy is wrapped in a small LeRobot-side adapter that maps the observation contract onto LeRobot's names (`observation.images.front`, `observation.images.wrist`, `observation.state`) and the action contract onto `send_action({"shoulder_pan.pos": …, …})`. The same adapter runs against the sim robot (`--robot.type=sim --robot.env.type=envhub`) and against the real follower, so the deployed path is exercised before hardware.

## 7. Lifecycle and failure handling

| Scenario | Behaviour |
| --- | --- |
| Local smoke test fails | Do not submit to the cluster; fix the configuration first |
| Training produces NaN | The `nan` termination catches it; locate the first environment and reward term in wandb, resume from the previous checkpoint |
| Cluster job fails | Distinguish an environment problem from a task problem using the logs and checkpoints; do not change the reward in response |
| Export | Automatic: every saved checkpoint gets a sibling `<run>.onnx` with the normalizer baked in. A hand-converted checkpoint loses the normalizer and the deployed observations go unnormalized |
| Image build fails on the cluster | Compare the cluster's CUDA driver version against the image's CUDA 12.8 base before changing the base image |

## 8. Open items

| ID | Question | Blocks | Recommendation |
| --- | --- | --- | --- |
| D1 | Cluster access and deploy manifest | §4 | The Job manifest and the submit script are in the repository; only the local manifest copy and a pushed image are missing |
| D5 | How the base is driven in simulation | The `lekiwi` embodiment | Velocity-type actuators with the same kinematics constants as §6.2; no physical omni-wheel model (many contacts, hard to calibrate) |
| D7 | Whether the base needs its own policy or a high-level command | The `lekiwi` embodiment | Keep the first release's base under high-level velocity commands from the arm policy, not a separate locomotion policy |
