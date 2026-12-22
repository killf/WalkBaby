"""SO-101 机械臂"""

JOINT_GRIPPER = "gripper"
JOINT_ALL: tuple[str, ...] = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)

CAMERA_WRIST = "wrist_cam"
CAMERA_WRIST_ID = 0

BODY_BASE = "base"