# Task Design — Pick the Cube and Place It in the Box

This document defines the first target: train the SO-101 arm to pick the target cube off the table and put it into the box beside it. Embodiment and directory conventions: [Project Structure](../project-structure.md). Runtime and commands: [Training and Deployment](../deployment-design/training-and-deployment.md).

Annotation convention: **[confirmed]** backed by code, a file or a measurement; **[proposed]** this round's recommendation; **[open]** blocks implementation.

## 1. Goal and success definition

**[confirmed]** The policy starts from a home pose, finds the target cube among coloured distractors on the table, pinches it, lifts it, carries it over the box beside it, and releases it into the box.

**Success criterion**: the cube's centre lies inside the box's inner footprint and below the rim top, and stays there for 0.5 s. Reaching the criterion terminates the episode and pays a one-time bonus. The first version terminates as soon as the cube is inside, without the 0.5 s hold.

Out of scope: several target cubes, stacking, snapping bricks together.

Because the target is identified by **colour**, the policy must use the camera; a state-only policy cannot tell the target cube from the green, blue and yellow distractors.

## 2. Embodiment model

### 2.1 Arm — Menagerie `robotstudio_so101`

**[confirmed]** The arm model is MuJoCo Menagerie's `robotstudio_so101` (Apache-2.0), the same model LeRobot vendors in its EnvHub environment `lerobot/so101-tabletop-mujoco`. It is adopted unchanged rather than rebuilt from URDF, because its joint names are identical to LeRobot's `so101_follower`:

| Joint | Range (rad) | Note |
| --- | --- | --- |
| `shoulder_pan` | −1.91986 … +1.91986 | |
| `shoulder_lift` | −1.74533 … +1.74533 | |
| `elbow_flex` | −1.69000 … +1.69000 | 5° calibration offset already applied |
| `wrist_flex` | −1.65806 … +1.65806 | |
| `wrist_roll` | −2.74385 … +2.84121 | |
| `gripper` | −0.17453 … +1.74533 | −10° … +100° |

**[confirmed]** Masses: total model 0.6454 kg; arm links 0.4850 kg (`shoulder` 0.100, `upper_arm` 0.103, `lower_arm` 0.104, `wrist` 0.079, `gripper` 0.087, `moving_jaw` 0.012). The LeKiwi URDF claims 5.208 kg for the arm subtree and 17.324 kg for the whole robot — an order of magnitude more than the manufacturer geometry implies — so **the URDF masses are not used as the arm's inertial reference**.

**[confirmed]** The model already carries an STS3215 servo model in its `sts3215` default class: `damping=0.60`, `frictionloss=0.052`, `armature=0.028`, `position kp=998.22 kv=2.731`, `forcerange ±2.94 N·m`. The servo is therefore a PD with force saturation, not pure proportional: `gainprm[0]` is `kp`, and the velocity gain sits in `biasprm[2] = -kv`. The export metadata reads `joint_stiffness = 998.22` and `joint_damping = 2.731`.

### 2.2 Base — LeKiwi

`lekiwi` adds the LeKiwi chassis, three omni wheels (`base_left_wheel`, `base_back_wheel`, `base_right_wheel`) and the two camera mounts. The base MJCF is generated from the LeKiwi URDF by `robot/build_lekiwi_mjcf.py`, with collision geometry reduced to primitives and mesh visuals decimated.

**[confirmed]** The URDF declares all nine joints as `continuous` with no limits, and all 45 collision bodies as meshes (a single omni-wheel STL is ≈ 15.7 MB). Both are corrected during conversion: the six arm joints take the limits above, the wheels stay continuous, and collisions become primitives.

### 2.3 Corrections that remain open

| ID | Issue | Evidence | Handling |
| --- | --- | --- | --- |
| M1 | Joint limits absent in the LeKiwi URDF | All nine joints are `continuous` | Arm limits from §2.1; wheels stay continuous |
| M2 | Masses and inertias untrustworthy | URDF total 17.32 kg vs the arm's 0.485 kg in Menagerie | Arm inertia from Menagerie; base and wheel masses to be replaced with measured values |
| M3 | All collisions are meshes | 45 mesh collision bodies, 15.7 MB per wheel STL | Primitives for collision, decimated meshes for visuals |
| M4 | Wrist and gripper axis conventions differ between sources | LeKiwi URDF `arm_wrist_roll` axis (0, 0.4226, −0.9063), `arm_gripper` (0, −0.9063, −0.4226); the official URDF uses (0, 1, 0) and (0, 0, 1) | Do not copy axes: verify the opening direction and the zero pose against the physical arm and LeRobot's calibration |
| M5 | Base inertias to be measured | — | Scale the chassis and wheels to weighed values before training |

### 2.4 Actuators — no BAM

**[confirmed]** `better-actuator-models` is dropped: its `mjlab` extra pins `mjlab>=1.3,<1.4`, `mujoco-warp>=3.7,<3.8` and `warp-lang>=1.12,<1.13`, none of which coexist with mjlab 1.6.1 (mujoco-warp 3.11, warp-lang 1.20).

**[proposed]** Use mjlab 1.6.1's built-in `BuiltinDcMotorActuatorCfg` (native MuJoCo `<dcmotor>`), seeded with the STS3215 identification results BAM already publishes for `feetech_sts3215_7_4V` / `m6`:

| Parameter | BAM value |
| --- | --- |
| `kt` (torque constant) | 1.2753202369 |
| `ke` (back-EMF constant) | ≈ `kt` |
| `R` (armature resistance) | 2.7534212144 |
| `armature` (rotor inertia) | 0.0215642901 |
| Coulomb friction | 0.0533134816 |
| Viscous friction | 0.0281605370 |
| Command delay | 0.00498 s |

These values are consistent with Menagerie's `frictionloss=0.052` and `armature=0.028`, and with its `forcerange ±2.94 N·m` stall torque. Supply voltage, `effort_limit` and the command delay still need to be matched against the real kit's battery range and measured lag.

### 2.5 Penalty sign convention

**[confirmed]** In mjlab 1.6.1, `manipulation_mdp.joint_velocity_hinge_penalty` returns `(excess**2).sum(dim=-1)`, which is **≥ 0**, although its docstring says "Returns a negative penalty". The weight must therefore be **negative**, exactly as in the `lift_cube` template. `mdp.action_rate_l2`, `mdp.action_acc_l2`, `mdp.joint_pos_limits`, `mdp.joint_torques_l2` and `mdp.joint_vel_l2` also return ≥ 0 and take negative weights.

A penalty function written in this repository that returns ≤ 0 takes a **positive** weight instead. The check that settles it either way: on every run, every `Episode_Reward/<penalty>` in wandb must be ≤ 0.

## 3. Object and scene

### 3.1 The target, the distractors and the box

**[confirmed]** The target is a **30 mm cube**, on the table. Its mass must be measured; the validation runs used 10 g, the mass LeRobot gives its 30 mm wooden cube.

- Distractors: green, blue and yellow cubes of the same size, elsewhere on the table.
- Box: inner 90 mm, rim 35 mm above a 4 mm floor, 4 mm walls — LeRobot's proportions. It sits beside the target, and the release happens above the rim, so the jaws never enter the box.
- Table: flat surface; the cube's initial pose is randomised within a fixed range.

### 3.2 Measured grasp geometry

Measured directly on the Menagerie model with MuJoCo, arm at LeRobot's reference pose `[0, −22, 54, 58, 0]` degrees, gripper pointing straight down:

| Gripper angle | Fingertip separation | Fixed fingertip height | Moving fingertip height |
| --- | --- | --- | --- |
| +100° | 129.9 mm | 4.62 mm | 81.2 mm |
| +70° | 102.6 mm | 4.62 mm | 42.7 mm |
| +40° | 68.4 mm | 4.62 mm | 14.2 mm |
| +10° | 29.7 mm | 4.62 mm | 3.3 mm |
| −10° | 4.4 mm | 4.62 mm | 7.5 mm |

**[confirmed]** The jaw body reaches **≈ 6.6 mm below the pinch point** (the midpoint of the two fingertip clusters) at the pinch angles that matter. A cube resting on the table can therefore be pinched only if the pinch point is at least 6.6 mm above the table and still below the cube's top — for a 30 mm cube that is a comfortable window, for a 16 mm cube a narrow one.

**[confirmed]** The gripper needs about **1.5 s of simulated time** to close through 110°: the STS3215's velocity ceiling is ≈ 5.1 rad/s, so a closing phase shorter than that leaves the jaws part-way and the measurement is meaningless.

### 3.3 Measured pick-and-place results

Full cycle in simulation: solve a grasp pose with the pinch point on the cube → close over 1.5 s → lift to 110 mm → carry over the box → release above the rim → check the cube rests inside.

| Cube | Mass | Pinch height | Grip angle after closing | Lifted to | In box | Result |
| --- | --- | --- | --- | --- | --- | --- |
| 16 mm | 2.3 g | 8 / 10 / 12 / 14 mm | −10.0° (fully closed) | 8.0 mm (no lift) | no | **FAIL at every pinch height** |
| 18 mm | 3.2 g | 8 / 10 / 12 / 14 mm | −10.0° (fully closed) | 9.0 mm (no lift) | no | **FAIL at every pinch height** |
| 20 mm | 4.5 g | 12.0 mm | 0.2° | 85.2 mm | yes | PASS |
| 24 mm | 7.8 g | 14.4 mm | 4.5° | 84.2 mm | yes | PASS |
| **30 mm** | 10.0 g | 18.0 mm | 9.4° | 81.1 mm | yes | **PASS** |
| 40 mm | 24.0 g | 24.0 mm | 18.2° | 83.5 mm | yes | PASS |

**[confirmed]** At 16 and 18 mm the jaws touch the cube but close past it: the pinch angle is at or near full closure, so only the two fingertip spheres (radius 0.75 mm) touch, and the cube is squeezed out sideways. From 20 mm upward the jaws stop on the cube with several degrees of travel left, the flat pads engage, and the cube is carried and released into the box. **The 30 mm target sits comfortably inside the working range.**

**[confirmed]** The pick-and-place was then replayed **inside the registered mjlab environment** (`WalkBaby-PickCube-ArmOnly`, 240 Hz physics, 30 Hz policy) with a hand-solved trajectory instead of a policy: the cube is grasped, lifted to about 81 mm, carried over the box and released, and the `success` termination fires. The hand-scripted descent is not clean — the jaws clip the cube on the way down, so it is pushed into the table and turns about 10° while closing — which is the part the policy is expected to learn. The table above was measured on a standalone MuJoCo scene at 210 Hz with a cube carrying `solref="0.01 1" priority="1"`; the repository's cube has neither, and both setups grasp and place the 30 mm cube.

### 3.4 Cameras

**[confirmed]** LeRobot's reference environment ships a `front` camera (480×640) and the arm's own `wrist_cam`, both driven at 30 Hz. The Menagerie model already contains the `wrist_cam`; the front camera is added by the scene file, as in `so101_tabletop.xml`.

## 4. Observation

**[proposed]** The policy observes images plus joint state, matching LeRobot's conventions so the same policy can be evaluated on the sim robot and driven on the real one:

| Observation | Shape | Source |
| --- | --- | --- |
| `observation.images.front` | 128×128×3 float | Front camera |
| `observation.images.wrist` | 128×128×3 float | Wrist camera |
| `observation.state` | 6 (arm only) / 9 (lekiwi) float32 | Joint positions relative to the HOME pose for the arm; base velocity for the chassis |

The base slot in `observation.state` is zero-filled in `arm_only` rather than removed, so both embodiments share one observation layout.

The first version runs both cameras at **128×128**: a 30 mm cube seen from the front camera at ~0.39 m spans about 6 % of the image height, so at 64 px it would be ~4 px and its colour unreadable, while 480×640 would multiply the rendering cost for every environment. The deployment adapter resizes the real camera frames to the same 128×128 before feeding the policy.

**[open] D8** The image encoder is settled for the first version: mjlab's `mjlab.rl.spatial_softmax:SpatialSoftmaxCNNModel` with a two-layer CNN and spatial softmax, fed by an independent `camera` observation group mapped into both actor and critic. Whether a larger encoder or a higher resolution pays for its cost is still open.

## 5. Action

**[proposed]** Absolute joint position targets, in the units LeRobot uses.

| Action item | Dim | Form | Notes |
| --- | --- | --- | --- |
| `joint_pos` | 6 | Absolute joint position target, radians | One `JointPositionActionCfg` over all six joints, `scale=0.5` around the HOME pose, exactly like mjlab's `lift_cube` template. mjlab's ONNX metadata builder looks the action term up by the name `joint_pos`, so it must stay a single term |
| `base_vel` | 3 | Body velocity command (vx, vy, ω) | `lekiwi` only |

Action dimension is 6 or 9 depending on the embodiment. The action semantics match LeRobot's `so101-joint-degrees-v1` (`semantics` in `LEROBOT_SIM`), so deployment is a direct pass-through to `send_action({"shoulder_pan.pos": …, …})` with the degree conversion done in the adapter.

Control rate: **30 Hz**, matching LeRobot's environment and the real driver's 30 Hz ceiling. Simulation timestep 1/240 s with `decimation=8` gives exactly 30 Hz, so training and deployment share one rate and no resampling is needed. (The model's own `<option>` is 0.005 s, which cannot divide 1/30 into an integer number of substeps: 0.005 × 6 would be 33.3 Hz.)

## 6. Reward

The skeleton follows mjlab's manipulation template (`staged_position_reward` plus `bring_object_reward`), extended with a grasp gate, a placement term and a completion bonus.

| Reward term | Weight | Form | Basis |
| --- | --- | --- | --- |
| `reach` | +1.0 | Gaussian on the grasp-site-to-cube distance, `std=0.10` | mjlab template |
| `grasp` | +0.5 | Any contact between the gripper subtree and the target cube | Makes "push the cube along" worthless |
| `lift` | +1.0 | Gaussian on the cube's height, `std=0.05`, gated on `grasp` | mjlab template plus gate |
| `place` | +1.0 | Gaussian on the cube's distance to the box centre, gated on `grasp` | New; the second half of the task |
| `success` | +10.0 | One-time bonus on the §1 criterion | Completion definition |
| `action_rate_l2` | −0.01 | Action change rate | Smoothness |
| `joint_pos_limits` | −10.0 | Joints near their limits | mjlab template |
| `joint_vel_hinge` | −0.01 → −1.0 | Joint speed over the limit | Negative weight: the function returns ≥ 0 (§2.5) |

The `microduck_rl` reward rules apply:

- A positive reward must not be gated on a bad state, so the policy cannot settle into the cheapest acceptable pose.
- Arrival rewards must be rate-limited or staged, so that arriving early does not pay every step.
- Each penalty term's weighted value must be ≤ 0 in wandb; check every run.
- Smoothness penalties are increased only after the skill is learned; the curriculum starts near zero.

## 7. Terminations

| Term | Condition |
| --- | --- |
| `time_out` | Episode length limit, 10 s at 30 Hz (300 steps) |
| `success` | §1 criterion met |
| `cube_dropped` | The cube falls below the table surface or leaves the workspace |
| `ee_workspace_collision` | Contact force between the gripper subtree and the workspace (table and box) exceeds 10 N |
| `nan` | Non-finite physics state, via mjlab's `nan_detection` |

## 8. Curriculum

| Stage | Content |
| --- | --- |
| S1 | Cube at a fixed pose; learn to approach and pinch |
| S2 | Cube position randomised in the workspace |
| S3 | Cube orientation randomised |
| S4 | Carry and release into the box |
| S5 | Increase `joint_vel_hinge`, widen domain randomization |

Stage boundaries are set against capabilities the policy has already learned. If a metric drops exactly at a boundary, the pacing is wrong: lengthen the stage or defer the change.

The first version implements only the `joint_vel_hinge` weight schedule (−0.01 → −0.1 → −1.0, switching at 500 and 1000 iterations). The cube pose is randomised from the first step (±30 mm in x and y, ±0.35 rad yaw) instead of being staged, so S1–S5 are not separate stages yet.

## 9. Domain randomization

| Object | Parameter | Range | Notes |
| --- | --- | --- | --- |
| Cube | Position, orientation | Curriculum-controlled | |
| Cube | Mass | ±20% | |
| Cube | Size tolerance | ±0.1 mm | |
| Distractors | Position, colour | Randomised | Colour must never coincide with the target's |
| Fingertip | Sliding friction | 0.3 – 1.5 | mjlab template values |
| Fingertip | Torsional friction | 1e-4 – 2e-2 | Log-uniform |
| Fingertip | Rolling friction | 1e-5 – 5e-3 | Log-uniform |
| Table | Sliding friction | **[open]** | |
| Actuator | Supply voltage | Real battery range | `BuiltinDcMotorActuatorCfg` voltage limit |
| Actuator | Command delay | Measured on the real kit | |
| Observations | Camera noise, lighting, image jitter | | Must not hide the target's colour |

No randomization may accumulate across resets.

Wired up in the first version: cube pose, distractor pose, and the three fingertip friction terms (as `startup` events with `operation="abs"`, so they cannot accumulate). The remaining rows are designed but not implemented.

## 10. Acceptance

| Level | Evidence | Criterion |
| --- | --- | --- |
| Model | `scripts/check_model.py` report | M1–M5 resolved; fingertip separation at the open limit exceeds the target width |
| Geometry | Pick-and-place script | A 30 mm cube is grasped, carried and released into the box in simulation (§3.3) |
| Configuration | CPU unit tests | Observation and action dimensions, joint indices, reward signs, limits, fingertip clearance |
| Training smoke | 64 envs × 5 iterations | No NaN, every reward term computable, ONNX exportable |
| Task | Success-rate curve | Fixed-pose and randomised-pose success rates reach the agreed baseline (**[open] D6**) |

Report actual rollout behaviour, not "it works".

## 11. Open items

| ID | Question | Blocks |
| --- | --- | --- |
| D2 | Real arm: SO-ARM100 or SO-ARM101 | M4 calibration, HOME pose, limit directions |
| D6 | Success-rate acceptance baseline | §10 |
| D8 | Observation encoder and image resolution | §4, the training compute budget |
| D9 | Box size and position; whether the box is fixed or randomised | §3.1, the `place` reward and the success criterion |
| D10 | The cube's real mass and material | §3.1, the grasp force and the DR ranges |
