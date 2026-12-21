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

**[confirmed]** The task drives the arm model's own XML actuators, one per joint, named `<joint>`. They are position servos with the STS3215 gains of §2.1, and every one of them is `ctrllimited`. No DC-motor model is layered on top.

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

**[confirmed]** Every cost function of `PickCubeEnv` returns a value **≤ 0** and takes a **positive** weight; every reward returns ≥ 0 and also takes a positive weight. `REWARD_WEIGHTS` therefore contains no negative numbers, and a sign error cannot double-negate a penalty into a reward for the violation. The smoke test checks the weighted penalties on a real step.

The check that settles it at run time: on every run, every `reward/<penalty>` column in `logs/<experiment>/progress.csv` must be ≤ 0.

## 3. Object and scene

### 3.1 The target, the distractors and the box

**[confirmed]** The target is a **20 mm cube**, on the floor, 10 g. The width was re-measured in this repository's own scene and 20 mm is the only size the gripper holds reliably (§3.3); 30 mm is pinched by an edge and dropped. The real cube must be measured.

- Distractors: green, blue and yellow cubes of the same size, elsewhere on the floor.
- Box: inner 90 mm, rim 35 mm above a 4 mm floor, 4 mm walls — LeRobot's proportions. Those numbers live in `trash/open_box.xml` and nowhere else: the environment reads the clear width and the rim back from the compiled model, and a randomized width is a scaling of it. It sits beside the target, and the release happens above the rim, so the jaws never enter the box.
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

**[confirmed]** The jaw body reaches **≈ 6.6 mm below the pinch point** (the midpoint of the two fingertip clusters) at the pinch angles that matter. A cube resting on the floor can therefore be pinched only if the pinch point is at least 6.6 mm above the floor and still below the cube's top — for a 20 mm cube that is a comfortable window, for a 16 mm cube a narrow one.

**[confirmed]** The gripper needs about **1.5 s of simulated time** to close through 110°: the STS3215's velocity ceiling is ≈ 5.1 rad/s, so a closing phase shorter than that leaves the jaws part-way and the measurement is meaningless.

### 3.3 Measured pick-and-place results

Full cycle in simulation: solve a grasp pose with the pinch point on the cube → close over 1.5 s → lift to 110 mm → carry over the box → release above the rim → check the cube rests inside.

The table below is the original measurement, taken on a standalone 210 Hz scene
whose cube carried `solref="0.01 1" priority="1"`. **It does not reproduce in
this repository's scene** — the re-measurement follows it.

| Cube | Mass | Pinch height | Grip angle after closing | Lifted to | In box | Result |
| --- | --- | --- | --- | --- | --- | --- |
| 16 mm | 2.3 g | 8 / 10 / 12 / 14 mm | −10.0° (fully closed) | 8.0 mm (no lift) | no | **FAIL at every pinch height** |
| 18 mm | 3.2 g | 8 / 10 / 12 / 14 mm | −10.0° (fully closed) | 9.0 mm (no lift) | no | **FAIL at every pinch height** |
| 20 mm | 4.5 g | 12.0 mm | 0.2° | 85.2 mm | yes | PASS |
| 24 mm | 7.8 g | 14.4 mm | 4.5° | 84.2 mm | yes | PASS |
| **30 mm** | 10.0 g | 18.0 mm | 9.4° | 81.1 mm | yes | **PASS** |
| 40 mm | 24.0 g | 24.0 mm | 18.2° | 83.5 mm | yes | PASS |

**[confirmed]** At 16 and 18 mm the jaws touch the cube but close past it: the pinch angle is at or near full closure, so only the two fingertip spheres (radius 0.75 mm) touch, and the cube is squeezed out sideways.

**Re-measured in this repository's own scene** (240 Hz, the cube's own contact
parameters, 9 attempts per size with the cube placed on the pinch point and the
jaws closed on it). The table above was measured on a standalone 210 Hz scene
whose cube carried `solref="0.01 1" priority="1"`; that does not transfer, and
what decides the outcome is not the cube's width alone but whether the jaws stop
on it or close past it:

| Cube | Grip rate | What happens |
| --- | --- | --- |
| 10 mm | 0/9 | squeezed out, the jaws close to 4.4 mm |
| 15 mm | 0/9 | squeezed out |
| 18 mm | 2/9 | squeezed out |
| **20 mm** | **8/9** | the flat pads stop on the cube's faces, it is carried |
| 25 mm | 1/9 | the closing scoop lifts the cube 16 mm, it is pinched by an edge and drops |
| 30 mm | 1/9 | same |

**[confirmed]** The closing is an arc, so the moving jaw scoops the cube upward
as it closes. For a 30 mm cube the jaws travel 33° and lift the cube 16 mm off
the floor, which leaves it pinched near its bottom edge: it is carried for a
moment and falls out as soon as the arm rises. A 20 mm cube is pinched almost
where the jaws meet it. **The target is therefore a 20 mm cube**
(`CubeSpec.size`), which is also the lower edge the jaws can hold at all.

**[confirmed]** The same measurement puts the closing angle in play: with the
cube's yaw aligned with the closing direction the grip succeeds 3 times out of 3
up to 25° of skew, and fails from 30° on. The cube's yaw is therefore drawn from
±0.1 rad only, and `reach` pays for the angle explicitly.

### 3.4 Cameras

**[confirmed]** The arm model carries `wrist_cam`, and it is the scene's only camera. The policy renders **only the wrist camera**, at 128×96 — the 3:4 aspect of the real wrist camera (480×640) — because the gripper and the floor in front of it are what the policy needs to see, and every extra camera multiplies the render cost of every environment.

## 4. Observation

**[confirmed]** The policy observes the wrist image plus joint state, matching LeRobot's conventions so the same policy can be evaluated on the sim robot and driven on the real one:

| Observation | Shape | Source |
| --- | --- | --- |
| `agent_pos` | 24 float32 | Joint positions relative to HOME (6), joint velocities (6), previous action (6), end-effector pose (6) |
| `pixels.wrist_cam` | 128×96×3 uint8 | Wrist camera |

The observation speaks the vocabulary Gymnasium and LeRobot share: `agent_pos` is
the actor's proprioception, `pixels` is the camera, and the caller adds
`environment_state` when the policy is conditioned on an instruction. The
cube's position (3 numbers) is not in the observation at all: it is on the
environment as `critic_state`.

The cube pose is privileged: the critic sees it and the actor never does, so
the actor has to look at the image to find the target. The smoke test asserts
that moving the cube leaves the actor's observation unchanged, and a second
one asserts that the actor's encoder is blind to the privileged vector while
the critic's is not.

**[confirmed]** LeRobot's SAC builds the critic from the policy's own input
features, so the privileged vector has to be plumbed in explicitly
(`train.PrivilegedCriticEncoder`): the critic's encoder reads one extra key,
`observation.privileged`, and the actor's encoder does not know that key at
all — it only reads `observation.state`, `observation.environment_state` and
the images. The critic's encoder *wraps* the actor's, so the two share the
weights underneath: the visual features are trained by the critic's TD loss,
which is the strong signal, and the actor uses them with the gradient
detached (LeRobot's `shared_encoder` semantics). Measured: splitting the two
encoders and letting the actor's policy gradient train the visual encoder on
its own pushed the reach distance from 104 mm to 176 mm after 4 000 steps.
The privileged key must not become an input of the exported ONNX — the real
robot has no idea where the cube is.

**[open] The privileged critic's benefit is not established.** The same seed,
the same scenes and the same initial weights, the only difference being
whether the critic sees the cube: over 12 000 steps the reach distance was
79.3 mm with it and 82.4 mm without, and the two curves run together. It is on
by default because the task design asks for it and it costs nothing — not
because it was measured to help. `PRIVILEGED_CRITIC` in `train.py` turns it off;
use `--seed` and several seeds before believing either number.

**[confirmed]** The end-effector pose in `agent_pos` is the pinch point's world
position (3) and the jaw closing direction (3). It is proprioception — it says
where the hand is, not where the cube is — so the camera stays the only channel
that carries the cube. It is there because without it the policy has to
recover the forward kinematics from the joint angles and then solve the inverse
kinematics implicitly; measured over 12 000 steps, a policy without it never
got closer to the cube than its starting distance (the distance oscillated
between 33 mm and 301 mm with no trend). LeRobot's own deployment pipeline
computes exactly this from the measured joints
(`forward_kinematics_joints_to_ee_observation`), so the deployment side has the
same number available.

In training the actor's proprioception gets uniform noise (±0.01 rad, ±1.5 rad/s); `play` mode disables it. The end-effector pose is not given extra noise: it is derived from the joints, so it inherits their noise.

**[confirmed] D8, settled** The encoder is LeRobot's own, not ours: `GaussianActorPolicy` reads the wrist image with four convolutions (32 channels, 7×7/5×5/3×3/3×3, stride 2), pools the maps to a 8-wide spatial grid and projects them to the latent; the image's latent, the instruction's latent and the joint state are then concatenated, so one policy reads "move the gripper to the red cube" and "carry the red cube over to the trash can" as different instructions. What the repository owns is the observation contract — a 128×96 wrist frame in raw `[0, 255]` — and the camera that produces it.

The deployment adapter resizes the real camera frames to the same 128×96 and feeds them as raw `[0, 255]` bytes. The `/255` scaling is done by LeRobot's own observation processor and has to be inside the exported graph; the deployment side must not apply it again. There is no mean/std observation normalizer in the training path yet, so there is none to bake in.

## 5. Action

**[confirmed]** Absolute joint position targets, in the units LeRobot uses.

| Action item | Dim | Form | Notes |
| --- | --- | --- | --- |
| `joint_pos` | 6 | `ctrl = HOME + a · (limit − HOME)`, radians | The policy outputs a normalized `a` per joint; the environment maps it onto that joint's own range, adding the HOME pose and the travel |
| `base_vel` | 3 | Body velocity command (vx, vy, ω) | `lekiwi` only, not implemented |

The exported ONNX therefore emits `a`, not joint angles: the deployment side must apply the same per-joint mapping, or the arm will not move the way the policy intends. The scale is per joint and not one number for the whole arm: with a single scale the gripper cannot close onto the cube and the arm cannot turn far enough to reach it (§3.3).

**[confirmed]** The target is **rate-limited**: the goal handed to the motors may not
be further than `MAX_RELATIVE_TARGET` = 0.05 rad from the measured joint position
at that moment. This is LeRobot's own rule — `so_follower.send_action` clamps
every motor's goal to `max_relative_target` from the present position
(`ensure_safe_goal_position`) — so the training environment copies it instead of
inventing a different one. The deployment driver must be configured with the
same value, in the units it uses (degrees): `max_relative_target = 2.86`.

The rate limit is not only fidelity. The action is normalized, so `±1` is a
joint's whole travel; SAC's exploration noise starts at a standard deviation of
1.0, which puts the mean `|a|` at 0.6 and the mean change between two
consecutive actions at 0.75. Without a rate limit that is the joint target
teleporting across most of its range every 1/30 s, the arm slews at its
velocity ceiling in a random direction, and every state transition is noise.
With the limit the same noise moves the target by at most 0.05 rad per step:
measured over a random policy, the largest joint displacement per step fell
from 109 mrad to 67 mrad.

The action semantics match LeRobot's `so101-joint-degrees-v1` (`semantics` in `LEROBOT_SIM`), so deployment is a direct pass-through to `send_action({"shoulder_pan.pos": …, …})` with the degree conversion done in the adapter.

Control rate: **30 Hz**, matching LeRobot's environment and the real driver's 30 Hz ceiling. Simulation timestep 1/240 s with `decimation=8` gives exactly 30 Hz, so training and deployment share one rate and no resampling is needed. (The model's own `<option>` is 0.005 s, which cannot divide 1/30 into an integer number of substeps: 0.005 × 6 would be 33.3 Hz.)

## 6. Reward

The skeleton follows the staged reach → grasp → lift → place structure, with hard state-based gates.

| Reward term | Weight | Form | Basis |
| --- | --- | --- | --- |
| `reach` | +1.0 | `exp(−d²/σ_d²)·exp(−skew²/σ_a²)` on the grasp-site-to-cube distance `d` and the jaw-to-face skew, `σ_d` 0.10→0.05 and `σ_a` 1.00→0.45 on the §8 curriculum | Staged approach |
| `grasp` | +0.5 | 1.0 while the jaws are closed on the target cube | Makes "push the cube along" worthless |
| `lift` | +1.0 | `min(1, h / 30 mm)`, the cube's height **above the floor**, gated on `grasp` | Lift, not slide |
| `place` | +1.0 | `exp(−d²/σ²)` on the cube's distance to the point **above the bin's rim**, `σ=0.08`, gated on `grasp` | The second half of the task |
| `success` | +10.0 | 1.0 on the step the §1 criterion is met | The episode ends on that step |
| `action_rate` | +0.01 | −‖a − a_prev‖² | Smoothness; a cost, so the weighted value is ≤ 0 |
| `joint_pos_limits` | +10.0 | −Σ distance past the joint range | A cost |
| `joint_vel_hinge` | +0.01 → +1.0 | −Σ joint speed over 2.0 rad/s | A cost; the weight follows `JOINT_VEL_CURRICULUM` |

The `microduck_rl` reward rules apply:

- A positive reward must not be gated on a bad state, so the policy cannot settle into the cheapest acceptable pose.
- Arrival rewards must be rate-limited or staged, so that arriving early does not pay every step.
- Each penalty term's weighted value must be ≤ 0 in `progress.csv`; check every run.
- Smoothness penalties are increased only after the skill is learned; the curriculum starts near zero.

**`grasp` means the cube is pinched between the two jaws, not touched.** Two
conditions, both measured: the fixed and the moving jaw must both touch the
cube, *and* their contact normals must point roughly opposite. A touch on one
corner is not a grasp — the cube is nudged and falls out as soon as the arm
moves. The earlier criterion (contact plus a jaw gap narrower than the cube) was
wrong on both counts: the fingertips are not the surfaces that grip, so their
separation reads 20.7 mm while the pads hold a 30 mm cube, and "any jaw touched
the cube" let the wrist camera bump the cube and count as a grasp.

**`lift` measures the height gained, not the height.** A cube resting on the
floor has its bottom at 0, and `exp(−h²/σ²)` with `σ=0.05` scores that 1.0 — so
a cube that is merely *pinched* and still lying on the floor would bank the full
lift reward, which is exactly what the gate is supposed to prevent. `lift` is
therefore a ramp: `min(1, h / 30 mm)`, zero while the cube lies on the floor,
one once it is 3 cm up, and still multiplied by the grasp gate.

**`reach` measures position *and* the closing angle.** The jaws close along the
gripper body's x axis, and a cube pinched across a corner is unreliable: at
more than ~30° from a face normal, 8 of 9 attempts fail. `reach` therefore
multiplies the distance kernel by a second one on the angle between the closing
direction and the cube's face normals. The cube's face normals are horizontal,
so that one term also forces the jaws to be level — a tilted gripper only ever
touches an edge.

**`place` points above the rim.** The goal is the point over the bin at rim height
plus half the cube, so "carry it over" means carrying it *high*: a cube dragged
along the floor scores ~0.77 and never reaches the stage's 0.5 threshold on its
own.

**What the RL actually optimizes.** One policy walks the four stages of an
episode — reach → grasp → carry → release — and each stage pays the reward
terms it has reached so far, plus every penalty
(`pick_cube.subtask_reward(rewards, terms)`). The later stages' terms are never
paid, so a policy cannot farm a cheaper reward that belongs further down the
sequence, but the three costs above are always in the objective. The logged
`reward/<term>` columns are the window means of the weighted values, and
`terminated/<cause>` counts the episodes that ended on that cause inside the
window.

**A stage pays its prerequisites too.** `lift` and `place` are gated on the gripper
holding the cube, and that grasp is taught in the previous stage. If the grasp stage
did not also pay `reach`, the policy would wander off the cube while it was trying to
pinch — measured on this scene: inside the grasp-stage windows `reach` fell to 0.03
and `grasp` stayed at 0, because closing the jaws never touched anything.

**The stages must share one episode.** `lift` and `place` are gated on the gripper
holding the cube, and that grasp happens in the *previous* stage of the same
episode. Four separately trained policies therefore cannot learn the last three
stages: trained alone, the policy never grasps the cube, so it never sees a
reward at all — measured on this scene, `place` sat at 7e-4 and `grasp` at 0.005
over 2 600 steps. One policy, with the instruction and the paid term switching
when the stage advances, learns the whole sequence in a single run.

**Time-limit truncation is not termination.** A 300-step episode that runs out of
time is truncated, not terminated: its next state still has value, so the
transition is stored with `done=False` and the critic bootstraps from it. Only a
real end condition (`success`, `cube_dropped`, `ee_workspace_collision`, `nan`)
sets `done=True`.

## 7. Terminations

| Term | Condition |
| --- | --- |
| `time_out` | Episode length limit, 10 s at 30 Hz (300 steps) |
| `success` | §1 criterion met |
| `cube_dropped` | The cube falls below the floor surface |
| `ee_workspace_collision` | Contact force between the gripper subtree and the floor exceeds 10 N |
| `nan` | Non-finite physics state |

`step()` returns the per-condition booleans in `info["causes"]`, and the runner
writes their counts to `terminated/<cause>` in `progress.csv`. The weighted reward
terms travel the same way, in `info["rewards"]`. An untrained policy ends most of
its episodes on `ee_workspace_collision` within a few steps, which makes the mean
episode length look alarmingly short; that is the arm being thrown at the floor,
not a bug.

`progress.csv` also carries two raw columns, `diagnostic/pinch_distance` (the
pinch point's distance to the cube, in metres) and `diagnostic/skew` (the jaw
closing direction against the cube's face normal, in radians). They are there
because the reach kernels are on a curriculum: when the kernel tightens the same
distance buys a smaller reward, so `reward/reach` alone cannot tell a policy
that got worse from a scale that got stricter. Only the raw columns can be
compared across stages.

## 8. Curriculum

| Stage | Content |
| --- | --- |
| S1 | Cube at a fixed pose; learn to approach and pinch |
| S2 | Cube position randomised in the workspace |
| S3 | Cube orientation randomised |
| S4 | Carry and release into the box |
| S5 | Increase `joint_vel_hinge`, widen domain randomization |

Stage boundaries are set against capabilities the policy has already learned. If a metric drops exactly at a boundary, the pacing is wrong: lengthen the stage or defer the change.

The first version implements two schedules. The `joint_vel_hinge` weight schedule (0.01 → 0.1 → 1.0, switching at 25 000 and 50 000 environment steps) is keyed on the environment step count, not on the episode count: an untrained policy's episodes end early on `ee_workspace_collision`, so the episode count races ahead for reasons that have nothing to do with learning, and the schedule would arrive at random. The **reach** kernels have their own schedule, keyed on the *progress ratio* of the run (0.10 m / 1.0 rad → 0.07 m / 0.7 rad at the half → 0.05 m / 0.45 rad at 80 %), because the position and the closing-angle kernels have to be tight enough for a real grip but loose enough that the policy gets a gradient before it can reach the cube at all. Measured: with the tight kernels from the first step the reach reward sat at 1e-3 for 2 000 steps; with the wide ones it is 0.12 after 200 steps. The tightening also has to be gentle — a step that shrinks the kernel faster than the policy improves cuts the signal it is currently learning from: tightening from 10 cm to 5 cm at a quarter of the run dropped the reward from 0.07 to 1e-4, because the policy was still 13 cm away at that point.

The cube pose is randomised from the first step (±30 mm in x and y, ±0.1 rad yaw) instead of being staged, so S1–S5 are not separate stages yet.

## 9. Domain randomization

| Object | Parameter | Range | Notes |
| --- | --- | --- | --- |
| Cube | Position, orientation | x 130–220 mm, y −160–−30 mm, ±0.1 rad yaw | Implemented, every scene drawn (`CUBE_POSITION_RANGE`, `CUBE_YAW_RANGE`). The yaw is small because the grip only holds within ~25° of a face normal (§3.3) |
| Cube | Colour | The whole hue circle | Implemented, every scene drawn (`CUBE_HUE_RANGE`) |
| Trash can | Position | x 150–230 mm, y 50–150 mm | Implemented, every scene drawn (`TRASH_POSITION_RANGE`) |
| Cube | Size tolerance | ±0.1 mm | Implemented, `RandomizationConfig.cube_size` |
| Trash can | Size, colour | ±5 mm, ±10° hue | Implemented, `RandomizationConfig.trash_size` / `trash_hue` |
| Ground | Style | One of ten | Implemented, `RandomizationConfig.ground_style` |
| Robot | Colour | ±10° hue | Implemented, `RandomizationConfig.robot_hue`; only fires when `PickCubeConfig.robot_color` is set |
| Cube | Mass | ±20% | Designed, not implemented |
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
and the sizes, colours and positions are written whole.

A reset does not randomize. It restores the initial state of the scene that is
already in the model, so the same picture comes back episode after episode. The
scene is drawn when the environment is created, and a training run draws another
one at each episode boundary.

A step never resets either. When an episode ends the environment stays where it
ended, and the caller — the runner, `play`, the viewer — calls `reset()` to
start the next one.

The environment is a Gymnasium env: `reset()` returns `(obs, info)` and
`step(action)` returns `(obs, reward, terminated, truncated, info)`. It is
registered as `gym_walkbaby/pick_cube`, the id LeRobot's tooling builds it by,
and `train.py` declares that id as an `EnvConfig` of type `walkbaby`.

`step(action)` commands the arm. `step_idle()` advances the physics without
commanding anything, so the arm holds its pose: that is what the viewer steps
through, since it has no policy to draw an action from.

The randomization is always on: `RandomizationConfig` holds the ranges and the
environment applies them to every scene it draws — the cube's size and hue, the
bin's size and hue, the ground's style, the robot's colour, the cube's pose and
the fingertip friction. The curriculum of §8 widens the randomization at S5.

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
colour stays muted so it cannot be mistaken for the green distractor cube. The
bin stands upright — its rotation is written out when it is placed — and all
four walls reach the same height, so the cube goes in from above.


## 10. Acceptance

| Level | Evidence | Criterion |
| --- | --- | --- |
| Model | `tests/test_smoke.py` | The smoke test drives the gripper closed through the action interface and pins a grasp that actually holds the cube (§3.3) |
| Geometry | Pick-and-place script | A 20 mm cube is pinched by the flat pads and carried in this repository's scene (§3.3); the smoke test pins that grasp |
| Configuration | `tests/test_smoke.py` | Control rate, observation split, reward signs, the grasp geometry |
| Training smoke | One environment × 60 policy steps | No NaN, every reward term computable, every penalty ≤ 0, the policy written next to the log |
| Export | Not implemented yet | The ONNX graph has to take `state (batch, 24)`, `image (batch, 128, 96, 3)` and the instruction embedding, and emit `action (batch, 6)`, with the `/255` scaling inside |
| Task | Success-rate curve | Fixed-pose and randomised-pose success rates reach the agreed baseline (**[open] D6**) |

Report actual rollout behaviour, not "it works".

**Runs are reproducible.** `train --seed` pins the scene draws, the policy's
initial weights and SAC's sampling. Without it two runs differ in their initial
weights alone, and the reach distance moves by 40 mm between them — so a change
cannot be told apart from luck. Two configurations can only be compared when
the seed is fixed.

## 11. Open items

| ID | Question | Blocks |
| --- | --- | --- |
| D2 | Real arm: SO-ARM100 or SO-ARM101 | M4 calibration, HOME pose, limit directions |
| D6 | Success-rate acceptance baseline | §10 |
| D9 | Box size and position; whether the box is fixed or randomised | §3.1, the `place` reward and the success criterion |
| D10 | The cube's real mass and material | §3.1, the grasp force and the DR ranges |
| D11 | Carry the cube over the bin and release it with a scripted trajectory | §3.3, §10 |

D8 (observation encoder and image resolution) is settled in §4.
