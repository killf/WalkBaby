"""Validate the SO-101 arm and the workspace model.

Prints the facts the task design depends on: joint limits, actuator gains,
masses, fingertip clearance for the target cube, and the box geometry.
Exits non-zero when an invariant fails.

    uv run scripts/check_model.py
"""

import sys

import mujoco
import numpy as np

from walkbaby.robot import so101_constants as so101
from walkbaby.robot import workspace as ws

FAILURES: list[str] = []


def check(condition: bool, message: str) -> None:
    print(f"  [{'ok' if condition else 'FAIL'}] {message}")
    if not condition:
        FAILURES.append(message)


def tip_positions(model: mujoco.MjModel, data: mujoco.MjData, names) -> np.ndarray:
    return np.array(
        [data.geom_xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n)] for n in names]
    )


def main() -> int:
    print("== SO-101 arm ==")
    arm = so101.get_spec().compile()
    data = mujoco.MjData(arm)

    print("joints:")
    for name in so101.ALL_JOINTS:
        jid = mujoco.mj_name2id(arm, mujoco.mjtObj.mjOBJ_JOINT, name)
        lo, hi = arm.jnt_range[jid]
        aid = mujoco.mj_name2id(arm, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        gain = arm.actuator_gainprm[aid][0]
        kv = -arm.actuator_biasprm[aid][2]
        flo, fhi = arm.actuator_forcerange[aid]
        print(
            f"  {name:<14} range [{lo:+.4f}, {hi:+.4f}] rad | kp {gain:7.2f} | "
            f"kv {kv:5.3f} | torque +-{fhi:.2f} N*m"
        )
        home = so101.HOME_JOINT_POS[name]
        check(lo <= home <= hi, f"{name} HOME {home:+.4f} inside its range")

    total_mass = float(arm.body_mass.sum())
    print(f"total mass {total_mass:.4f} kg")
    check(total_mass < 1.0, "arm mass is the Menagerie value, not the inflated URDF value")

    gripper_id = mujoco.mj_name2id(arm, mujoco.mjtObj.mjOBJ_JOINT, so101.GRIPPER_JOINT)
    gripper_adr = arm.jnt_qposadr[gripper_id]
    print(f"fingertip separation for a {ws.CUBE_SIZE * 1000:.0f} mm cube:")
    separations = {}
    for angle in (so101.GRIPPER_RANGE[1], 0.0, so101.GRIPPER_RANGE[0]):
        data.qpos[:] = 0.0
        data.qpos[gripper_adr] = angle
        mujoco.mj_forward(arm, data)
        fixed = tip_positions(arm, data, so101.FIXED_TIP_GEOMS).mean(axis=0)
        moving = tip_positions(arm, data, so101.MOVING_TIP_GEOMS).mean(axis=0)
        separations[angle] = float(np.linalg.norm(moving - fixed))
        print(f"  gripper {np.degrees(angle):+7.2f} deg -> {separations[angle] * 1000:7.2f} mm")

    check(
        separations[so101.GRIPPER_RANGE[1]] > ws.CUBE_SIZE,
        f"open gripper ({separations[so101.GRIPPER_RANGE[1]] * 1000:.1f} mm) clears the cube",
    )
    check(
        separations[so101.GRIPPER_RANGE[0]] < ws.CUBE_SIZE,
        f"closed gripper ({separations[so101.GRIPPER_RANGE[0]] * 1000:.1f} mm) is blocked by the cube",
    )
    check(
        ws.CUBE_SIZE >= 0.020,
        f"cube {ws.CUBE_SIZE * 1000:.0f} mm is above the 20 mm measured grasp threshold",
    )

    print("\n== workspace ==")
    space = ws.get_spec().compile()
    wdata = mujoco.MjData(space)
    for geom in ("table", "box_floor", "box_wall_px", "box_wall_nx", "box_wall_py", "box_wall_ny"):
        check(mujoco.mj_name2id(space, mujoco.mjtObj.mjOBJ_GEOM, geom) >= 0, f"{geom} present")
    for camera in ("front", "top"):
        check(mujoco.mj_name2id(space, mujoco.mjtObj.mjOBJ_CAMERA, camera) >= 0, f"camera {camera} present")
    mujoco.mj_forward(space, wdata)
    px = wdata.geom_xpos[mujoco.mj_name2id(space, mujoco.mjtObj.mjOBJ_GEOM, "box_wall_px")]
    nx = wdata.geom_xpos[mujoco.mj_name2id(space, mujoco.mjtObj.mjOBJ_GEOM, "box_wall_nx")]
    inner = float(px[0] - nx[0]) - 0.004
    print(f"box inner width {inner * 1000:.1f} mm, rim {ws.BOX_RIM * 1000:.0f} mm, "
          f"floor {ws.BOX_FLOOR * 1000:.0f} mm")
    check(inner > ws.CUBE_SIZE, "box inner width holds the cube")

    print()
    if FAILURES:
        print(f"{len(FAILURES)} check(s) failed:")
        for message in FAILURES:
            print(f"  - {message}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
