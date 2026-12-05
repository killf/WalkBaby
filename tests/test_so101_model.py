"""Model-level invariants for the SO-101 arm and the workspace.

Plain MuJoCo only: no GPU, no warp, no mjlab scene. These lock the facts the
task design depends on, so a model or constant change that breaks them fails
here instead of after a training run.
"""

import mujoco
import numpy as np
import pytest

from walkbaby.robot import so101_constants as so101
from walkbaby.robot import workspace as ws


@pytest.fixture(scope="module")
def arm_model() -> mujoco.MjModel:
    return so101.get_spec().compile()


@pytest.fixture(scope="module")
def workspace_model() -> mujoco.MjModel:
    return ws.get_spec().compile()


def _geom_pos(model, data, name):
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
    assert gid >= 0, f"geom {name} missing from the model"
    return data.geom_xpos[gid].copy()


def _tip_separation(model, gripper_angle):
    data = mujoco.MjData(model)
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, so101.GRIPPER_JOINT)
    data.qpos[model.jnt_qposadr[jid]] = gripper_angle
    mujoco.mj_forward(model, data)
    fixed = np.mean([_geom_pos(model, data, n) for n in so101.FIXED_TIP_GEOMS], axis=0)
    moving = np.mean([_geom_pos(model, data, n) for n in so101.MOVING_TIP_GEOMS], axis=0)
    return float(np.linalg.norm(moving - fixed))


def test_home_pose_inside_joint_ranges(arm_model):
    for name, value in so101.HOME_JOINT_POS.items():
        jid = mujoco.mj_name2id(arm_model, mujoco.mjtObj.mjOBJ_JOINT, name)
        assert jid >= 0, f"joint {name} missing from the model"
        lo, hi = arm_model.jnt_range[jid]
        assert lo <= value <= hi, f"{name}={value} outside [{lo}, {hi}]"


def test_one_actuator_per_joint(arm_model):
    for name in so101.ALL_JOINTS:
        aid = mujoco.mj_name2id(arm_model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
        assert aid >= 0, f"actuator {name} missing from the model"


def test_gripper_range_matches_the_model(arm_model):
    jid = mujoco.mj_name2id(arm_model, mujoco.mjtObj.mjOBJ_JOINT, so101.GRIPPER_JOINT)
    lo, hi = arm_model.jnt_range[jid]
    assert so101.GRIPPER_RANGE == pytest.approx((lo, hi), abs=1e-6)


def test_open_gripper_clears_the_cube(arm_model):
    """At the open limit the fingertips must be further apart than the cube."""
    separation = _tip_separation(arm_model, so101.GRIPPER_RANGE[1])
    assert separation > ws.CUBE_SIZE, (
        f"open gripper separation {separation * 1000:.1f} mm does not clear a "
        f"{ws.CUBE_SIZE * 1000:.0f} mm cube"
    )


def test_closed_gripper_is_narrower_than_the_cube(arm_model):
    """A full close must still be blocked by the cube, otherwise it cannot be gripped."""
    separation = _tip_separation(arm_model, so101.GRIPPER_RANGE[0])
    assert separation < ws.CUBE_SIZE


def test_cube_size_above_the_measured_threshold():
    """Below 20 mm the jaws close past the cube and it is squeezed out.

    Measured in simulation: 16 mm and 18 mm fail at every pinch height, 20 mm
    and above are picked up and placed. See docs/task-design/pick-cube.md.
    """
    assert ws.CUBE_SIZE >= 0.020


def test_arm_mass_is_not_the_inflated_urdf_value(arm_model):
    """The LeKiwi URDF claims 5.2 kg for the arm subtree; Menagerie says 0.49 kg."""
    total = float(arm_model.body_mass.sum())
    assert total < 1.0, f"arm model mass {total:.3f} kg looks like the URDF values"


def test_workspace_has_table_box_and_cameras(workspace_model):
    for geom in ("table", "box_floor", "box_wall_px", "box_wall_nx", "box_wall_py", "box_wall_ny"):
        assert mujoco.mj_name2id(workspace_model, mujoco.mjtObj.mjOBJ_GEOM, geom) >= 0
    for camera in ("front", "top"):
        assert mujoco.mj_name2id(workspace_model, mujoco.mjtObj.mjOBJ_CAMERA, camera) >= 0


def test_box_inner_width_holds_the_cube(workspace_model):
    inner_half = ws.BOX_INNER / 2.0
    assert inner_half > ws.CUBE_SIZE / 2.0
    # The walls sit at +- (inner_half + wall/2) from the box centre.
    data = mujoco.MjData(workspace_model)
    mujoco.mj_forward(workspace_model, data)
    px = _geom_pos(workspace_model, data, "box_wall_px")
    nx = _geom_pos(workspace_model, data, "box_wall_nx")
    assert px[0] - nx[0] == pytest.approx(ws.BOX_INNER + 0.004, abs=1e-6)


def test_target_spawn_is_clear_of_the_box():
    dx = abs(ws.CUBE_SPAWN[0] - ws.BOX_CENTER[0])
    dy = abs(ws.CUBE_SPAWN[1] - ws.BOX_CENTER[1])
    outer_half = ws.BOX_INNER / 2.0 + 0.004
    assert dx > outer_half + ws.CUBE_SIZE / 2.0 or dy > outer_half + ws.CUBE_SIZE / 2.0
