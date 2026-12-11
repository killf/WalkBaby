# Task Design — Pick the Cube and Place It in the Box

This document defines the first target: train the SO-101 arm to pick the target cube off the floor and put it into the box beside it. Embodiment and directory conventions: [Project Structure](../project-structure.md). Runtime and commands: [Training and Deployment](../deployment-design/training-and-deployment.md).

Annotation convention: **[confirmed]** backed by code, a file or a measurement; **[proposed]** this round's recommendation; **[open]** blocks implementation.

## 1. Goal and success definition

**[confirmed]** The policy starts from a home pose, finds the target cube among coloured distractors on the floor, pinches it, lifts it, carries it over the box beside it, and releases it into the box.

**Success criterion**: the cube's centre lies inside the box's inner footprint and below the rim top. Meeting the criterion terminates the episode and pays the `success` bonus on that step. The 0.5 s hold is not implemented in the first version.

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

**[confirmed]** The model already carries an STS3215 servo model in its `sts3215` default class: `damping=0.60`, `frictionloss=0.052`, `armature=0.028`, `position kp=998.22 kv=2.731`, `forcerange ±2.94 N·m`. The servo is therefore a PD with force saturation, not pure proportional: `gainprm[0]` is `kp`, and the velocity gain sits in `biasprm[2] = -kv`.

### 2.2 Base — LeKiwi

`lekiwi` is designed, not implemented. It adds the LeKiwi chassis, three omni wheels (`base_left_wheel`, `base_back_wheel`, `base_right_wheel`) and the two camera mounts. The base MJCF would be generated from the LeKiwi URDF, with collision geometry reduced to primitives and mesh visuals decimated.

**[confirmed]** The URDF declares all nine joints as `continuous` with no limits, and all 45 collision bodies as meshes (a single omni-wheel STL is ≈ 15.7 MB). Both would have to be corrected during conversion: the six arm joints take the limits above, the wheels stay continuous, and collisions become primitives.

### 2.3 Corrections that remain open

| ID | Issue | Evidence | Handling |
| --- | --- | --- | --- |
| M1 | Joint limits absent in the LeKiwi URDF | All nine joints are `continuous` | Arm limits from §2.1; wheels stay continuous |
| M2 | Masses and inertias untrustworthy | URDF total 17.32 kg vs the arm's 0.485 kg in Menagerie | Arm inertia from Menagerie; base and wheel masses to be replaced with measured values |
| M3 | All collisions are meshes | 45 mesh collision bodies, 15.7 MB per wheel STL | Primitives for collision, decimated meshes for visuals |
| M4 | Wrist and gripper axis conventions differ between sources | LeKiwi URDF `arm_wrist_roll` axis (0, 0.4226, −0.9063), `arm_gripper` (0, −0.9063, −0.4226); the official URDF uses (0, 1, 0) and (0, 0, 1) | Do not copy axes: verify the opening direction and the zero pose against the physical arm and LeRobot's calibration |
| M5 | Base inertias to be measured | — | Scale the chassis and wheels to weighed values before training |

### 2.4 Actuators — the model's own STS3215

**[confirmed]** The task drives the arm model's own XML actuators, one per joint, named `robot/<joint>`. They are position servos with the STS3215 gains of §2.1, and every one of them is `ctrllimited`. No DC-motor model is layered on top.

**[proposed]** A later fidelity upgrade can replace them with a motor model seeded with the parameters `better-actuator-models` publishes for `feetech_sts3215_7_4V` / `m6`. BAM itself is not a dependency — it pins `mjlab`, `mujoco-warp` and `warp-lang`, none of which this repository uses.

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

**[confirmed]** Every cost function of `PickCubeEnv` returns a value **≤ 0** and takes a **positive** weight; every reward returns ≥ 0 and also takes a positive weight. `REWARD_WEIGHTS` therefore contains no negative numbers, and a sign error cannot double-negate a penalty into a reward for the violation. `tests/test_pick_cube.py` asserts both halves: all weights positive, and the weighted penalties non-positive on a real step.

The check that settles it at run time: on every run, every `reward/<penalty>` column in `logs/<experiment>/progress.csv` must be ≤ 0.

## 3. Object and scene

### 3.1 The target, the distractors and the box

**[confirmed]** The target is a **30 mm cube**, on the floor, 10 g — the mass LeRobot gives its 30 mm wooden cube. The real one must be measured.

- Distractors: green, blue and yellow cubes of the same size, elsewhere on the floor.
- Box: inner 90 mm, rim 35 mm above a 4 mm floor, 4 mm walls — LeRobot's proportions. It sits beside the target, and the release happens above the rim, so the jaws never enter the box.
- Floor: there is no table. The arm stands on the ground and the cubes and the bin stand beside it, so the floor is the workspace surface; the cube's initial pose is randomised within a fixed range.

### 3.2 Measured grasp geometry

Measured directly on the Menagerie model with MuJoCo, arm at LeRobot's reference pose `[0, −22, 54, 58, 0]` degrees, gripper pointing straight down:

| Gripper angle | Fingertip separation | Fixed fingertip height | Moving fingertip height |
| --- | --- | --- | --- |
| +100° | 129.9 mm | 4.62 mm | 81.2 mm |
| +70° | 102.6 mm | 4.62 mm | 42.7 mm |
| +40° | 68.4 mm | 4.62 mm | 14.2 mm |
| +10° | 29.7 mm | 4.62 mm | 3.3 mm |
| −10° | 4.4 mm | 4.62 mm | 7.5 mm |

**[confirmed]** The jaw body reaches **≈ 6.6 mm below the pinch point** (the midpoint of the two fingertip clusters) at the pinch angles that matter. A cube resting on the floor can therefore be pinched only if the pinch point is at least 6.6 mm above the floor and still below the cube's top — for a 30 mm cube that is a comfortable window, for a 16 mm cube a narrow one.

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

**[confirmed, measured before the migration]** The pick-and-place was then replayed inside the registered environment (`WalkBaby-PickCube-ArmOnly`, 240 Hz physics, 30 Hz policy) with a hand-solved trajectory instead of a policy: the cube is grasped, lifted to about 81 mm, carried over the box and released, and the `success` termination fires. The hand-scripted descent is not clean — the jaws clip the cube on the way down, so it is pushed into the table and turns about 10° while closing — which is the part the policy is expected to learn. The table above was measured on a standalone MuJoCo scene at 210 Hz with a cube carrying `solref="0.01 1" priority="1"`; the repository's cube has neither, and both setups grasp and place the 30 mm cube.

**[open] D11** That replay ran on the previous, mjlab-based environment. The scene, the 30 Hz control rate and the contact sensors are the same in the current stack, and `tests/` locks the fingertip clearance, but the scripted cycle has not been repeated since the migration.

### 3.4 Cameras

**[confirmed]** The arm model carries `wrist_cam`, and it is the scene's only camera. The policy renders **only the wrist camera**, at 128×96 — the 3:4 aspect of the real wrist camera (480×640) — because the gripper and the floor in front of it are what the policy needs to see, and every extra camera multiplies the render cost of every environment.

## 4. Observation

**[confirmed]** The policy observes the wrist image plus joint state, matching LeRobot's conventions so the same policy can be evaluated on the sim robot and driven on the real one:

| Observation | Shape | Source |
| --- | --- | --- |
| `actor` | 18 float32 | Joint positions relative to HOME (6), joint velocities (6), previous action (6) |
| `critic` | 21 float32 | The actor's 18 without noise, plus the cube's position relative to the arm base (3) |
| `camera` | 128×96×3 uint8 | Wrist camera |

The cube pose is privileged: it is in the critic's vector and never in the actor's, so the actor has to look at the image to find the target. `tests/test_pick_cube.py` asserts that moving the cube leaves the actor's observation unchanged.

In training the actor's proprioception gets uniform noise (±0.01 rad, ±1.5 rad/s); `play` mode disables it.

**[confirmed] D8, settled** The encoder is `rl/vision.py`: two convolutions (3→16 k5 s2, 16→32 k3 s2, ELU) read out by a spatial softmax, which turns each feature map into the expected position of its activation. The image is average-pooled 2× to 64×48 before the convolutions, because MIOpen's dense-convolution backward pass is pathologically slow on the local AMD GPU (gfx1151) and the cost scales with the pixel count: one PPO update at 256 environments × 24 steps drops from 62 s to 24 s. A 30 mm cube still spans ~9 px at 64×48, which is enough to read its colour. The encoder is duplicated: actor and critic each own one, and the weights are not shared.

The deployment adapter resizes the real camera frames to the same 128×96 and feeds them as raw `[0, 255]` bytes; the `/255` scaling and the observation normalizer are inside the exported graph.

## 5. Action

**[confirmed]** Absolute joint position targets, in the units LeRobot uses.

| Action item | Dim | Form | Notes |
| --- | --- | --- | --- |
| `joint_pos` | 6 | `ctrl = HOME + 0.5 · a`, radians | One term over all six joints; the policy outputs `a`, the environment adds the HOME pose and the scale |
| `base_vel` | 3 | Body velocity command (vx, vy, ω) | `lekiwi` only, not implemented |

The exported ONNX therefore emits `a`, not joint angles: the deployment side must apply the same `HOME + 0.5 · a` mapping, or the arm will not move the way the policy intends.

The action semantics match LeRobot's `so101-joint-degrees-v1` (`semantics` in `LEROBOT_SIM`), so deployment is a direct pass-through to `send_action({"shoulder_pan.pos": …, …})` with the degree conversion done in the adapter.

Control rate: **30 Hz**, matching LeRobot's environment and the real driver's 30 Hz ceiling. Simulation timestep 1/240 s with `decimation=8` gives exactly 30 Hz, so training and deployment share one rate and no resampling is needed. (The model's own `<option>` is 0.005 s, which cannot divide 1/30 into an integer number of substeps: 0.005 × 6 would be 33.3 Hz.)

## 6. Reward

The skeleton follows the staged reach → grasp → lift → place structure, with hard state-based gates.

| Reward term | Weight | Form | Basis |
| --- | --- | --- | --- |
| `reach` | +1.0 | `exp(−d²/σ²)` on the grasp-site-to-cube distance, `σ=0.10` | Staged approach |
| `grasp` | +0.5 | 1.0 while any gripper-subtree body touches the target cube | Makes "push the cube along" worthless |
| `lift` | +1.0 | `exp(−h²/σ²)` on the cube's height above the floor, `σ=0.05`, gated on `grasp` | Lift, not slide |
| `place` | +1.0 | `exp(−d²/σ²)` on the cube's distance to the goal point in the box, `σ=0.08`, gated on `grasp` | The second half of the task |
| `success` | +10.0 | 1.0 on the step the §1 criterion is met | The episode ends on that step |
| `action_rate` | +0.01 | −‖a − a_prev‖² | Smoothness; a cost, so the weighted value is ≤ 0 |
| `joint_pos_limits` | +10.0 | −Σ distance past the joint range | A cost |
| `joint_vel_hinge` | +0.01 → +1.0 | −Σ joint speed over 2.0 rad/s | A cost; the weight follows `JOINT_VEL_CURRICULUM` |

The `microduck_rl` reward rules apply:

- A positive reward must not be gated on a bad state, so the policy cannot settle into the cheapest acceptable pose.
- Arrival rewards must be rate-limited or staged, so that arriving early does not pay every step.
- Each penalty term's weighted value must be ≤ 0 in `progress.csv`; check every run.
- Smoothness penalties are increased only after the skill is learned; the curriculum starts near zero.

## 7. Terminations

| Term | Condition |
| --- | --- |
| `time_out` | Episode length limit, 10 s at 30 Hz (300 steps) |
| `success` | §1 criterion met |
| `cube_dropped` | The cube falls below the floor surface |
| `ee_workspace_collision` | Contact force between the gripper subtree and the floor exceeds 10 N |
| `nan` | Non-finite physics state |

`step()` returns the per-condition booleans as its fifth value, and the runner writes their counts to `terminated/<cause>` in `progress.csv`. An untrained policy ends most of its episodes on `ee_workspace_collision` within a few steps, which makes the mean episode length look alarmingly short; that is the arm being thrown at the floor, not a bug.

## 8. Curriculum

| Stage | Content |
| --- | --- |
| S1 | Cube at a fixed pose; learn to approach and pinch |
| S2 | Cube position randomised in the workspace |
| S3 | Cube orientation randomised |
| S4 | Carry and release into the box |
| S5 | Increase `joint_vel_hinge`, widen domain randomization |

Stage boundaries are set against capabilities the policy has already learned. If a metric drops exactly at a boundary, the pacing is wrong: lengthen the stage or defer the change.

The first version implements only the `joint_vel_hinge` weight schedule (0.01 → 0.1 → 1.0, switching at 500 and 1000 iterations). The cube pose is randomised from the first step (±30 mm in x and y, ±0.35 rad yaw) instead of being staged, so S1–S5 are not separate stages yet.

## 9. Domain randomization

| Object | Parameter | Range | Notes |
| --- | --- | --- | --- |
| Cube | Position, orientation | ±30 mm, ±0.35 rad yaw | Implemented, every scene drawn |
| Distractors | Position, orientation | ±40 mm, full yaw | Implemented, every scene drawn |
| Cube | Size tolerance | ±0.1 mm | Implemented, `RandomizationConfig.cube_size` |
| Cube | Colour | Hue jitter | Implemented, `RandomizationConfig.cube_hue` |
| Bin | Position, size, colour, design | Configurable | Implemented, `RandomizationConfig.bin_*` |
| Ground | Style | One of ten | Implemented, `RandomizationConfig.ground_style` |
| Robot | Colour | Hue jitter | Implemented, `RandomizationConfig.robot_hue`; only fires when `SceneConfig.robot_color` is set |
| Cube | Mass | ±20% | Designed, not implemented |
| Distractors | Colour | Fixed per cube | The target's colour must never coincide with a distractor's |
| Fingertip | Sliding friction | 0.3 – 1.5 | Implemented |
| Fingertip | Torsional friction | 1e-4 – 2e-2 | Implemented, log-uniform |
| Fingertip | Rolling friction | 1e-5 – 5e-3 | Implemented, log-uniform |
| Observations | Joint position / velocity noise | ±0.01 rad, ±1.5 rad/s | Implemented, actor only |
| Floor | Sliding friction | **[open]** | |
| Actuator | Supply voltage | Real battery range | Needs the motor model of §2.4 |
| Actuator | Command delay | Measured on the real kit | | 
| Observations | Camera noise, lighting, image jitter | | Must not hide the target's colour |

The randomization lives in the environment (`PickCubeEnv.randomize_scene`) and is
written into the compiled model as absolute values, so no randomization may
accumulate across draws: the fingertip friction is written as an absolute value,
and the sizes, colours and positions are written whole. `tests/test_pick_cube.py`
resets twice and asserts that the friction is unchanged.

A reset does not randomize. It restores the initial state of the scene that is
already in the model, so the same picture comes back episode after episode. The
scene is drawn when the environment is created, and a training run draws another
one at each episode boundary.

A step never resets either. When an episode ends the environment stays where it
ended, and the caller — the runner, `play`, the viewer — calls `reset()` to
start the next one.

`step(action)` commands the arm. `step_idle()` advances the physics without
commanding anything, so the arm holds its pose: that is what the viewer steps
through, since it has no policy to draw an action from.

A run opts in with `train --dr`, which applies `DOMAIN_RANDOMIZATION`. Without it
every `RandomizationConfig` range stays `None`, so only the cube poses and the
fingertip friction change from one scene to the next; the curriculum of §8
widens the randomization at S5.

### 9.1 The surfaces are photographs

The ground and the bin carry vendored CC0 photographs of real materials (Poly
Haven and ambientCG; the licences sit next to the files). A procedurally
generated surface renders as flat colour, and the policy learns from exactly
what the wrist camera sees, so the scene has to look like the room it is meant
to imitate. Every style is compiled into the model, so the environment can
switch between them in place.

The bin's photograph is a grey detail map, so the bin's colour stays a scene
parameter and its hue can still be randomized. The bin is a woven basket: the
weave is what makes it read as a basket rather than a painted box, and its
colour stays muted so it cannot be mistaken for the green distractor cube. The bin stands upright and its
front — the low wall of the `low_front` design — faces the arm, so it is never
tilted, turned around or dropped on its side.


## 10. Acceptance

| Level | Evidence | Criterion |
| --- | --- | --- |
| Model | `tests/test_so101_model.py` | M1–M5 resolved; fingertip separation at the open limit exceeds the target width |
| Geometry | Pick-and-place script | A 30 mm cube is grasped, carried and released into the bin in simulation (§3.3); to be repeated on the current stack (D11) |
| Configuration | CPU unit tests | Control rate, observation split, reward signs, DR non-accumulation, scene options, name-based addressing |
| Training smoke | One environment × 5 iterations | No NaN, every reward term computable, every penalty ≤ 0, checkpoints written |
| Export | `--export-onnx` | The ONNX graph takes `state (batch, 18)` and `image (batch, 128, 96, 3)` and emits `action (batch, 6)`, with the normalizer inside |
| Task | Success-rate curve | Fixed-pose and randomised-pose success rates reach the agreed baseline (**[open] D6**) |

Report actual rollout behaviour, not "it works".

## 11. Open items

| ID | Question | Blocks |
| --- | --- | --- |
| D2 | Real arm: SO-ARM100 or SO-ARM101 | M4 calibration, HOME pose, limit directions |
| D6 | Success-rate acceptance baseline | §10 |
| D9 | Box size and position; whether the box is fixed or randomised | §3.1, the `place` reward and the success criterion |
| D10 | The cube's real mass and material | §3.1, the grasp force and the DR ranges |
| D11 | Re-run the scripted pick-and-place on the current stack | §3.3, §10 |

D8 (observation encoder and image resolution) is settled in §4.
