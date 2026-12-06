"""Model-level invariants for the SO-101 arm and the scene it works in.

Plain MuJoCo only: no GPU and no rendering. These lock the facts the task
design depends on, so a model or constant change that breaks them fails here
instead of after a training run.
"""

import mujoco
import numpy as np
import pytest

from walkbaby.scene import assemble
from walkbaby.scene import bin
from walkbaby.scene import so101


@pytest.fixture(scope="module")
def arm_model() -> mujoco.MjModel:
    return so101.get_spec().compile()


@pytest.fixture(scope="module")
def scene_model() -> mujoco.MjModel:
    return assemble.build_model(assemble.SceneConfig())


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
    size = assemble.DEFAULT_CUBES[0].size
    separation = _tip_separation(arm_model, so101.GRIPPER_RANGE[1])
    assert separation > size, (
        f"open gripper separation {separation * 1000:.1f} mm does not clear a "
        f"{size * 1000:.0f} mm cube"
    )


def test_closed_gripper_is_narrower_than_the_cube(arm_model):
    """A full close must still be blocked by the cube, otherwise it cannot be gripped."""
    separation = _tip_separation(arm_model, so101.GRIPPER_RANGE[0])
    assert separation < assemble.DEFAULT_CUBES[0].size


def test_cube_size_above_the_measured_threshold():
    """Below 20 mm the jaws close past the cube and it is squeezed out.

    Measured in simulation: 16 mm and 18 mm fail at every pinch height, 20 mm
    and above are picked up and placed. See docs/task-design/pick-cube.md.
    """
    assert assemble.DEFAULT_CUBES[0].size >= 0.020


def test_arm_mass_is_not_the_inflated_urdf_value(arm_model):
    """The LeKiwi URDF claims 5.2 kg for the arm subtree; Menagerie says 0.49 kg."""
    total = float(arm_model.body_mass.sum())
    assert total < 1.0, f"arm model mass {total:.3f} kg looks like the URDF values"


def test_scene_has_table_bin_and_cameras(scene_model):
    assert mujoco.mj_name2id(scene_model, mujoco.mjtObj.mjOBJ_GEOM, "workspace/table") >= 0
    for camera in ("workspace/front", "workspace/top"):
        assert mujoco.mj_name2id(scene_model, mujoco.mjtObj.mjOBJ_CAMERA, camera) >= 0
    for design in bin.DESIGNS:
        body = mujoco.mj_name2id(
            scene_model,
            mujoco.mjtObj.mjOBJ_BODY,
            f"{bin.prefix(design)}{bin.body_name(design)}",
        )
        assert body >= 0


def test_bin_inner_width_holds_the_cube(scene_model):
    spec = assemble.SceneConfig().bin
    inner_half = spec.inner / 2.0
    assert inner_half > assemble.DEFAULT_CUBES[0].size / 2.0
    data = mujoco.MjData(scene_model)
    mujoco.mj_forward(scene_model, data)
    px = _geom_pos(scene_model, data, f"{bin.prefix(spec.design)}wall_px")
    nx = _geom_pos(scene_model, data, f"{bin.prefix(spec.design)}wall_nx")
    assert px[0] - nx[0] == pytest.approx(spec.inner + spec.wall, abs=1e-6)


def test_target_spawn_is_clear_of_the_bin():
    cube = assemble.DEFAULT_CUBES[0]
    spec = assemble.SceneConfig().bin
    dx = abs(cube.position[0] - spec.position[0])
    dy = abs(cube.position[1] - spec.position[1])
    outer_half = spec.inner / 2.0 + spec.wall
    assert dx > outer_half + cube.size / 2.0 or dy > outer_half + cube.size / 2.0
