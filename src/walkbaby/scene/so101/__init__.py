"""SO-101 机械臂。

MuJoCo Menagerie 的 "robotstudio_so101"（Apache-2.0），连同它的 LICENSE 和网格一起
放在这里。它的关节名和执行器名与 LeRobot 的 "so101_follower" 完全一致，所以场景用的
就是 LeRobot 驱动的那套名字。

场景把机械臂作为 "so101/so101_fragment.xml" 引入：它的 body、默认类和舵机，文件里
不带任何路径——MuJoCo 找被引入文件的资产时会找错地方，所以网格和材质都放在场景文件
里，fragment 是这条臂的来源。
"""

import math

import mujoco
import numpy as np

##
# 名字。观测、动作和奖励里的选择器都用这些模式，任务代码里不写死任何关节下标。
##

GRIPPER_JOINT = "gripper"
ALL_JOINTS: tuple[str, ...] = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    GRIPPER_JOINT,
)

# 夹持点：两片钳口垫中间，立方体该待的地方。够取和抓取都以它为准。
PINCH_SITE = "pinch_point"

# 两片钳口各自所在的 body。夹住立方体就是这两个 body 同时碰它，而且碰在两侧。
FIXED_JAW_BODY = "gripper"
MOVING_JAW_BODY = "moving_jaw_so101_v1"

# 场景里唯一的相机：策略透过它看的腕部相机。
WRIST_CAMERA = "wrist_cam"

# 指尖处的 geom：真正碰到立方体的那些垫和球。钳口本体（fixed_jaw_box1/2、
# moving_jaw_box1）是故意排除的。
FINGERTIP_GEOMS = r"fixed_jaw_(box[3-7]|sph_tip[1-3])|moving_jaw_(box[2-3]|sph_tip[1-3])"

# 整条臂挂着的那个 body。
ARM_BODY = "base"

##
# 初始状态。臂折在地面上方、夹爪半开，所以零动作守住的姿态能下降到立方体两边。
##

GRIPPER_RANGE = (-0.1745329, 1.7453292)  # -10 度 .. +100 度
GRIPPER_MID = 0.5 * (GRIPPER_RANGE[0] + GRIPPER_RANGE[1])

HOME_JOINT_POS: dict[str, float] = {
    "shoulder_pan": 0.0,
    "shoulder_lift": math.radians(-60.0),
    "elbow_flex": math.radians(60.0),
    "wrist_flex": math.radians(35.0),
    "wrist_roll": 0.0,
    "gripper": GRIPPER_MID,
}


def ids(model: mujoco.MjModel) -> dict[str, np.ndarray]:
    """机械臂在模型里的各个地址，每一个都是按名字找到的。"""
    joints = np.array(
        [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in ALL_JOINTS]
    )
    actuators = np.array(
        [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name) for name in ALL_JOINTS]
    )
    assert (joints >= 0).all() and (actuators >= 0).all(), "场景里没有这条机械臂"
    return {
        "joints": joints,
        "qpos": model.jnt_qposadr[joints],
        "dof": model.jnt_dofadr[joints],
        "actuators": actuators,
    }
