"""The SO-101 arm.

The model is MuJoCo Menagerie's "robotstudio_so101" (Apache-2.0), vendored
unchanged in this directory together with its LICENSE. Its joint and actuator
names are identical to LeRobot's "so101_follower", so no name translation is
needed on deployment: the scene addresses the arm by the very names LeRobot
drives.

The scene file includes the arm as "so101/so101_fragment.xml", a copy of the
vendored model that scripts/generate_scene_fragments.py writes from it, so the
arm cannot drift from the file it came from.

Everything the task code needs to address the arm is here: the element names,
the HOME pose and the joint and geom patterns. Nothing is addressed by index.
"""

import math
from pathlib import Path

import mujoco

SO101_XML: Path = Path(__file__).parent / "so101.xml"
assert SO101_XML.exists(), f"missing SO-101 model: {SO101_XML}"

FRAGMENT_XML: Path = Path(__file__).parent / "so101_fragment.xml"
"""The arm as the scene file includes it."""

##
# Names. Selectors in observations, actions and rewards use these patterns;
# nothing in the task code hard-codes a joint index.
##

ARM_JOINTS: tuple[str, ...] = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
)
GRIPPER_JOINT = "gripper"
ALL_JOINTS: tuple[str, ...] = (*ARM_JOINTS, GRIPPER_JOINT)

# Site at the fingertips, used as the end-effector reference for reaching.
GRASP_SITE = "gripperframe"

# The scene's only camera: the wrist camera the policy looks through.
WRIST_CAMERA = "wrist_cam"

# Fingertip pads and tips: the geoms that actually touch the cube. The jaw
# bodies (fixed_jaw_box1/2, moving_jaw_box1) are deliberately excluded.
FINGERTIP_GEOMS = (
    r"fixed_jaw_(box[3-7]|sph_tip[1-3])|moving_jaw_(box[2-3]|sph_tip[1-3])"
)
FIXED_TIP_GEOMS: tuple[str, ...] = (
    "fixed_jaw_sph_tip1",
    "fixed_jaw_sph_tip2",
    "fixed_jaw_sph_tip3",
)
MOVING_TIP_GEOMS: tuple[str, ...] = (
    "moving_jaw_sph_tip1",
    "moving_jaw_sph_tip2",
    "moving_jaw_sph_tip3",
)
# The gripper subtree: fixed jaw, moving jaw and the wrist camera mount.
GRIPPER_BODY = "gripper"

# The body the whole arm hangs off, and the subtree the contact sensors watch.
ARM_BODY = "base"

##
# Initial state. Arm folded above the floor with the gripper half open, so a
# zero action holds a pose that can descend around the cube.
##

GRIPPER_RANGE = (-0.1745329, 1.7453292)  # -10 deg .. +100 deg
GRIPPER_MID = 0.5 * (GRIPPER_RANGE[0] + GRIPPER_RANGE[1])

HOME_JOINT_POS: dict[str, float] = {
    "shoulder_pan": 0.0,
    "shoulder_lift": math.radians(-60.0),
    "elbow_flex": math.radians(60.0),
    "wrist_flex": math.radians(35.0),
    "wrist_roll": 0.0,
    "gripper": GRIPPER_MID,
}

##
# Actuators. The model already declares one STS3215 position servo per joint
# (kp=998.22, kv=2.731, forcerange +-2.94 N*m, frictionloss=0.052, armature=0.028).
# The environment drives those servos directly, which keeps the simulation
# identical to the validated grasp runs.
#
# A later fidelity upgrade would replace them with an explicit DC-motor model
# seeded with BAM's STS3215 identification (kt=1.2753, R=2.7534, armature=0.0216,
# Coulomb 0.0533, viscous 0.0282); it needs the real kit's supply voltage and
# measured command delay first.
##


def get_spec():
    """The arm's own spec, as it is vendored."""
    return mujoco.MjSpec.from_file(str(SO101_XML))
