# AGENTS.md

RL training environments for WalkBaby — the LeKiwi mobile manipulator and its
SO-101 follower arm — built on [mjlab](https://github.com/mujocolab/mjlab)
(MuJoCo Warp) with PPO (rsl_rl). Policies are trained here at 30 Hz, exported to
ONNX, and deployed through LeRobot's `so101_follower` / `lekiwi` drivers.
Sim2real transfer is the whole point: every convention below exists because
breaking it produces a policy that works in the viewer and fails on hardware.

The first task is `WalkBaby-PickCube-ArmOnly`: pick a 30 mm target cube off the
table and drop it into the box beside it, among green, blue and yellow
distractors. The target is identified by **colour**, so a state-only policy
cannot solve it — the camera is load-bearing, not decoration.

## Commands

```bash
uv run list-envs                                                      # live task registry
uv run scripts/check_model.py                                         # model facts: limits, masses, fingertip clearance
uv run --with pytest pytest tests/                                    # CPU cfg invariants, no GPU needed
uv run train <TASK_ID> --env.scene.num-envs 64 --agent.max_iterations 5   # SMOKE TEST — always run first
uv run train <TASK_ID> --env.scene.num-envs 4096                      # full training, needs an NVIDIA GPU
uv run play <TASK_ID> --wandb-run-path <entity/project/run_id>
uv run train <TASK_ID> --agent.load-checkpoint model_XXXX.pt --agent.resume True
uv run scripts/submit_cluster.py --dry-run                         # kubectl client-side check, no cluster contact
uv run scripts/submit_cluster.py                                 # submit the training Job
```

A 5-iteration smoke test at 64 envs catches ~95 % of config errors for cents.
Never launch a long run without one.

## Repo map

- `src/walkbaby/tasks/mdp.py` — ALL custom MDP functions (observations,
  rewards, terminations). Add new functions here, grouped by role.
- `src/walkbaby/tasks/pick_cube_env_cfg.py` — the task cfg module: tuned
  constants at the top, then observation / action / event / reward / termination
  terms, the factory `make_pick_cube_env_cfg(play)` and the PPO runner cfg.
- `src/walkbaby/tasks/__init__.py` — task registration.
- `src/walkbaby/robot/so101_constants.py` — arm `EntityCfg`, HOME pose, actuator
  cfg, joint / geom / site name patterns.
- `src/walkbaby/robot/workspace.py` + `workspace.xml` — table, box, scene
  cameras and the four cubes.
- `src/walkbaby/robot/so101/` — MuJoCo Menagerie `robotstudio_so101`, vendored
  unchanged with its LICENSE.
- `scripts/check_model.py` — prints and checks the model facts the task design
  depends on.
- `scripts/submit_cluster.py` — `kubectl apply -f k8s.yaml`. `k8s.example.yaml` is
  the committed manifest; cluster-specific values — namespace, image, log PVC,
  scheduling — are edited in `k8s.yaml`, which git does not track.
  `WALKBABY_K8S_CFG` names the cluster kubeconfig.
- `tests/` — cfg-invariant and model-invariant tests (CPU, no GPU needed).

Dependencies point one way: `tasks` → `robot/*_constants` → `mjlab`. Nothing in
`src/walkbaby/` imports LeRobot; the ONNX file plus the observation/action
contract are the only interface to the deployment side.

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
- **Obs normalization is ON** → the normalizer must be baked into the exported
  ONNX. In-sim play hides the bug (it applies the normalizer anyway), so never
  hand-convert a checkpoint.
- **Policies are UNFILTERED** (no action low-pass in training). Don't add EMA
  filtering without a matched runtime flag and a transfer test.
- **Domain randomization must not accumulate across resets.** mjlab's `dr.*`
  ops with `operation="abs"` are non-accumulating by construction; a custom DR
  function must restore-then-apply.
- **The actor never sees the cube pose.** Only the critic gets `cube_pos`. If
  the actor gets it, the policy stops looking at the image and the colour
  disambiguation that makes the task real is silently lost.
- **Fixed-base entities need a reset event.** `reset_root_state_uniform` with
  empty ranges is the only thing that places the robot, the workspace and their
  cameras per environment; without it every environment stacks at the origin.

## Penalty sign convention (bit four envs)

mjlab 1.6.1's stock cost functions return **≥ 0**, including
`manipulation_mdp.joint_velocity_hinge_penalty`, whose docstring wrongly claims
"Returns a negative penalty". They therefore take a **NEGATIVE** weight. A
penalty written in this repository whose name ends in `_penalty` returns ≤ 0
and takes a **POSITIVE** weight. A negative weight on a self-negating penalty
double-negates into a reward for the violation and the policy will farm it.

**The infallible check: on every run, every `Episode_Reward/<penalty>` in wandb
must be ≤ 0.**

## Reward design — rules that were each learned the hard way

- **RL optimizes the letter of the reward.** Every under-specified degree of
  freedom will be exploited. Encode what counts as the behaviour in hard
  state-based gates, not in small penalty nudges.
- **Never gate a positive reward on being in a bad state** — the policy parks in
  the cheapest qualifying pose and farms it.
- **No jackpots:** any "reach X" reward must be rate-limited or staged. An
  arrival state that then pays per step buys arbitrary violence.
- **Gates must measure the thing, not a proxy.** `lift` and `place` are gated on
  jaw–cube contact so that pushing the cube along the table pays nothing.
- **Regularizers come in two kinds.** Motion-blockers penalize what the motion
  physically requires — keep them low. Smoothness (`action_rate_l2`) damps
  jitter without blocking slow big motions — safe to weight, but introduce it
  AFTER skill discovery (curriculum from ~0).
- **Compare reward mass, not weights, when copying regularizers between envs.**
  PPO sees relative advantage.
- **Tracking Gaussian std:** ≈ the error you still care about, not the max error.

## Training ops & reading a run

- Logs in `logs/<experiment_name>/`; resume with
  `--agent.load-checkpoint model_XXXX.pt --agent.resume True`.
- Watch per-iteration: mean reward rising AND episode length behaving as the task
  demands; every penalty term ≤ 0; the MAIN task terms actually growing (total
  reward can rise purely on regularizers while the cube never moves).
  `Episode_Reward/<term>` logs the WEIGHTED value.
- **Measure before theorizing.** When a run "fails", evaluate the actual
  checkpoint headlessly before changing rewards. Sim metrics can pass while the
  video fails the human eye — watch the video.
- Report what rollouts actually show, not "it works".

## Sim2real footguns

- **Verify grasp geometry in sim before training.** The jaw body sits ≈ 6.6 mm
  below the pinch point, and the STS3215 needs ≈ 1.5 s of simulated time to
  close through 110°. Cubes under 20 mm get squeezed out; 30 mm is inside the
  working range. `scripts/check_model.py` locks the clearance.
- **The arm model's own mass is the reference.** Menagerie says 0.485 kg for the
  arm links; the LeKiwi URDF claims 5.2 kg and is not used.
- **Actuators are the model's own STS3215 servos** (`XmlActuatorCfg` wrapping the
  XML actuators), not a DC-motor model. The BAM-identified parameters are
  recorded in `docs/task-design/pick-cube.md` §2.4 for a later fidelity
  upgrade, which needs the real kit's supply voltage and measured command delay.
- **A fresh `uv sync --frozen` is the ground truth** (the cluster runs one):
  anything that only works via manually-installed local packages will die
  remotely. Keep `pyproject.toml` honest.
- **Wheels are per-architecture and per-index.** `torch` and `warp-lang` must
  stay DIRECT dependencies with `[tool.uv.sources]` index bindings, because uv
  applies sources to direct dependencies only.
