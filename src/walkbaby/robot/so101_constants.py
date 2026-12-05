"""SO-101 arm: MJCF path, actuator and initial-state configuration.

The model is MuJoCo Menagerie's ``robotstudio_so101`` (Apache-2.0), vendored
unchanged under ``so101/``. Its joint and actuator names are identical to
LeRobot's ``so101_follower``, so no name translation is needed on deployment.
"""

import math
from pathlib import Path

import mujoco

from .workspace import TABLE_HEIGHT

SO101_XML: Path = Path(__file__).parent / "so101" / "so101.xml"
assert SO101_XML.exists(), f"missing SO-101 model: {SO101_XML}"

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

##
# Initial state. Arm folded above the table with the gripper half open, so a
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

# The arm is bolted to the table surface, which sits TABLE_HEIGHT above the
# floor (see workspace.py).

##
# Actuators. The model already declares one STS3215 position servo per joint
# (kp=998.22, kv=2.731, forcerange +-2.94 N*m, frictionloss=0.052, armature=0.028).
# Wrapping them keeps the simulation identical to the validated grasp runs.
#
# The planned fidelity upgrade is mjlab's BuiltinDcMotorActuatorCfg seeded with
# BAM's STS3215 identification (kt=1.2753, R=2.7534, armature=0.0216,
# Coulomb 0.0533, viscous 0.0282); it needs the real kit's supply voltage and
# measured command delay before it can replace the servos above.
##

def get_spec() -> mujoco.MjSpec:
    return mujoco.MjSpec.from_file(str(SO101_XML))


def get_so101_robot_cfg():
    """EntityCfg for the arm alone, base fixed at the env origin.

    mjlab is imported here, not at module scope: `import mjlab` loads every
    registered task package, and walkbaby.tasks imports this module, so a
    module-level import makes `import walkbaby.robot.so101_constants` circular
    and leaves the task unregistered.
    """
    from mjlab.actuator import XmlActuatorCfg
    from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

    return EntityCfg(
        init_state=EntityCfg.InitialStateCfg(
            pos=(0.0, 0.0, TABLE_HEIGHT),
            joint_pos=HOME_JOINT_POS,
            joint_vel={".*": 0.0},
        ),
        spec_fn=get_spec,
        articulation=EntityArticulationInfoCfg(
            actuators=(XmlActuatorCfg(target_names_expr=ALL_JOINTS),),
            soft_joint_pos_limit_factor=0.95,
        ),
    )
