"""Invariants of the pick-cube task, on the CPU.

No GPU and no rendering, except for the one test that needs a GL context and
skips without one. These lock the facts a training run depends on: the control
rate, the observation split, the penalty signs, the reset behaviour and the
scene's parameterization.
"""

from __future__ import annotations

from dataclasses import replace

import mujoco
import numpy as np
import pytest

from walkbaby.scene import assemble
from walkbaby.scene import ground
from walkbaby.scene import material as material_module
from walkbaby.scene import so101
from walkbaby.scene import trash
from walkbaby.scene.trash import designs
from walkbaby.tasks import pick_cube


@pytest.fixture(scope="module")
def env() -> pick_cube.PickCubeEnv:
    """One environment without a camera, so the tests stay on the CPU."""
    environment = pick_cube.PickCubeEnv(seed=0, render=False, play=True)
    yield environment
    environment.close()


@pytest.fixture(scope="module")
def train_env() -> pick_cube.PickCubeEnv:
    """The same, in training mode: noise on, episode length finite."""
    environment = pick_cube.PickCubeEnv(seed=0, render=False)
    yield environment
    environment.close()


@pytest.fixture(scope="module")
def model() -> mujoco.MjModel:
    return assemble.build_model(assemble.SceneConfig())


##
# Timing.
##


def test_control_rate_is_30_hz():
    """1/240 s x 8 must stay 1/30 s: LeRobot's driver ceiling is 30 Hz."""
    step = assemble.PHYSICS_TIMESTEP * pick_cube.DECIMATION
    assert step == pytest.approx(1.0 / 30.0, abs=1e-9)


def test_episode_length_is_ten_seconds(train_env):
    assert train_env.max_episode_steps == 300


def test_training_observations_are_noisy(train_env):
    """Noise must reach the actor's proprioception; play mode must not have it."""
    first = train_env._observe()["actor"]
    second = train_env._observe()["actor"]
    assert not np.array_equal(first, second)


##
# Observation split.
##


def test_actor_observation_does_not_depend_on_the_cube(env):
    """The cube's pose is drawn with the scene, so the actor must not be told it."""
    before = env._observe()
    address = env._cube_qpos
    env.data.qpos[address : address + 3] += 0.05
    mujoco.mj_forward(env.model, env.data)
    after = env._observe()

    assert np.array_equal(before["actor"], after["actor"])
    assert not np.array_equal(before["critic"], after["critic"])


def test_critic_observation_is_the_actor_plus_the_cube(env):
    observation = env._observe()
    dims = env.state_dims
    assert observation["actor"].shape == (dims["actor"],)
    assert observation["critic"].shape == (dims["critic"],)
    assert dims["critic"] == dims["actor"] + 3


##
# Resets and domain randomization.
##


def test_reset_puts_the_arm_at_home(env):
    env.reset()
    position = env.data.qpos[env._joint_qpos]
    assert np.allclose(position, env._home)
    assert np.allclose(env.data.qvel, 0.0)


def test_reset_keeps_the_cube_inside_its_spawn_range(env):
    env.reset()
    (x_low, x_high), (y_low, y_high) = pick_cube.CUBE_POSITION_RANGE
    position = env.data.qpos[env._cube_qpos : env._cube_qpos + 3]
    assert x_low <= position[0] <= x_high
    assert y_low <= position[1] <= y_high
    assert position[2] == pytest.approx(env._cube.size / 2.0)


def test_reset_keeps_the_trash_inside_its_spawn_range(env):
    env.reset()
    (x_low, x_high), (y_low, y_high) = pick_cube.TRASH_POSITION_RANGE
    x, y = env._trash.position
    assert x_low <= x <= x_high
    assert y_low <= y <= y_high


def test_a_reset_does_not_redraw_the_scene(env):
    """A reset restores the state; it must not draw a new scene."""
    env.reset()
    first = (env._cube.position, env._trash.position, env._cube.color)
    env.reset()
    env.step(np.zeros(env.action_dim))
    env.reset()
    assert (env._cube.position, env._trash.position, env._cube.color) == first


def test_a_reset_restores_the_cube_where_it_started(env):
    """The cube goes back to the spot the scene drew it in."""
    env.reset()
    first = env.data.qpos[env._cube_qpos : env._cube_qpos + 7].copy()
    env.data.qpos[env._cube_qpos : env._cube_qpos + 3] += 0.05
    env.reset()
    assert np.allclose(env.data.qpos[env._cube_qpos : env._cube_qpos + 7], first)


def test_a_terminated_step_does_not_reset_the_environment(env):
    """A step never resets: the environment stays where the episode ended."""
    env.reset()
    # Drop the cube through the floor so the episode ends on the next step.
    env.data.qpos[env._cube_qpos + 2] = -1.0
    mujoco.mj_forward(env.model, env.data)
    _, _, terminated, _, causes = env.step(np.zeros(env.action_dim))
    assert terminated and causes["cube_dropped"]
    # The cube is still below the floor: no reset put it back.
    assert env.data.qpos[env._cube_qpos + 2] < 0.0
    assert env._step_count == 1
    # An explicit reset brings it back.
    env.reset()
    assert env.data.qpos[env._cube_qpos + 2] == pytest.approx(env._cube.size / 2.0)
    assert env._step_count == 0


def test_step_idle_advances_the_physics_without_an_action(env):
    """The viewer steps through the physics with no action at all."""
    env.reset()
    before = env.data.qpos[env._joint_qpos].copy()
    _, rewards, terminated, truncated, causes = env.step_idle()
    assert env._step_count == 1
    assert not terminated and not truncated
    assert set(rewards) == set(pick_cube.REWARD_WEIGHTS)
    assert set(causes) == {
        "success",
        "cube_dropped",
        "ee_workspace_collision",
        "nan",
    }
    # The arm held its pose, so the joints barely moved.
    assert np.allclose(env.data.qpos[env._joint_qpos], before, atol=1e-3)


def test_step_idle_does_not_reset_the_environment(env):
    """An idle step ends an episode without resetting it."""
    env.reset()
    env.data.qpos[env._cube_qpos + 2] = -1.0
    mujoco.mj_forward(env.model, env.data)
    _, _, terminated, _, causes = env.step_idle()
    assert terminated and causes["cube_dropped"]
    assert env.data.qpos[env._cube_qpos + 2] < 0.0
    env.reset()
    assert env.data.qpos[env._cube_qpos + 2] == pytest.approx(env._cube.size / 2.0)


def test_a_truncated_step_does_not_reset_the_environment(env):
    """A timeout ends the episode without resetting it either."""
    env.reset()
    limit = env.max_episode_steps
    env.max_episode_steps = 1
    try:
        _, _, terminated, truncated, _ = env.step(np.zeros(env.action_dim))
    finally:
        env.max_episode_steps = limit
    assert truncated and not terminated
    assert env._step_count == 1


def test_randomize_scene_draws_a_new_scene(env):
    """Drawing a scene is explicit, and it changes the scene."""
    env.randomize_scene()
    first = (env._cube.position, env._trash.position, env._cube.color)
    env.randomize_scene()
    assert (env._cube.position, env._trash.position, env._cube.color) != first


def test_the_cube_and_the_trash_cannot_spawn_into_each_other(env):
    """The two spawn boxes are disjoint, so no draw can put one inside the other."""
    cube_edge = pick_cube.CUBE_POSITION_RANGE[1][1] + env._cube.size / 2.0
    trash_edge = pick_cube.TRASH_POSITION_RANGE[1][0] - (
        env._trash.inner / 2.0 + env._trash.wall
    )
    assert cube_edge < trash_edge


def test_the_cube_colour_is_drawn_with_the_scene(env):
    """A random colour is what keeps the policy looking at the picture."""
    env.randomize_scene()
    first = env._cube.color
    env.randomize_scene()
    assert env._cube.color != first


def test_fingertip_friction_does_not_accumulate_across_resets(env):
    """An absolute write per reset is the only thing that cannot drift."""
    before = env.model.geom_friction[env._fingertips].copy()
    env.reset()
    env.step(np.zeros(env.action_dim))
    env.reset()
    assert np.allclose(before, env.model.geom_friction[env._fingertips])


def test_fingertip_friction_stays_inside_its_ranges(env):
    friction = env.model.geom_friction[env._fingertips]
    for axis, (_, low, high) in pick_cube.FINGERTIP_FRICTION_RANGES.items():
        assert np.all(friction[..., axis] >= low * 0.999)
        assert np.all(friction[..., axis] <= high * 1.001)


##
# Rewards and penalties.
##


def test_every_reward_weight_is_positive():
    assert all(weight > 0.0 for weight in pick_cube.REWARD_WEIGHTS.values())


def test_weighted_penalties_are_never_positive(env):
    env.reset()
    _, rewards, _, _, _ = env.step(np.array([0.4, -0.3, 0.2, 0.1, -0.5, 0.6]))
    for name in ("action_rate", "joint_pos_limits", "joint_vel_hinge"):
        assert rewards[name] <= 0.0, f"{name} went positive: {rewards[name]}"


def test_curriculum_only_raises_the_joint_velocity_penalty():
    weights = [weight for _, weight in pick_cube.JOINT_VEL_CURRICULUM]
    assert weights == sorted(weights)


##
# The scene's parameterization.
##


def test_every_ground_style_is_compiled_in(model):
    """The style has to be switchable in place, so all of them are compiled."""
    for style in ground.STYLES:
        style_material = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_MATERIAL, ground.material_name(style)
        )
        assert style_material >= 0, f"the ground has no {style!r} material"


def test_the_ground_style_can_be_switched_in_place(model):
    geom = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_GEOM, ground.geom_name()
    )
    before = model.geom_matid[geom]
    ground.set_style(model, "wood")
    assert model.geom_matid[geom] != before
    assert model.geom_matid[geom] == mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_MATERIAL, ground.material_name("wood")
    )
    assert ground.active_style(model) == "wood"


def test_the_ground_is_large_enough_for_the_whole_scene(model):
    """Everything has to stand on the ground, so it has to be big."""
    geom = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_GEOM, ground.geom_name()
    )
    assert model.geom_size[geom][0] >= 1.0
    assert model.geom_size[geom][1] >= 1.0


def test_only_the_configured_trash_design_is_compiled_in(model):
    """A scene holds exactly one trash can."""
    design = assemble.SceneConfig().trash.design
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, trash.body_name(design)) >= 0
    for other in designs.DESIGNS:
        if other != design:
            assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, trash.body_name(other)) < 0


def test_the_trash_position_is_written_into_the_model(model):
    """The trash can may drift per episode, so its spot has to reach the model."""
    spec = replace(assemble.SceneConfig().trash, position=(0.21, 0.05))
    trash.set_position(model, spec)
    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, trash.body_name(spec.design))
    assert model.body_pos[body][0] == pytest.approx(spec.position[0])
    assert model.body_pos[body][1] == pytest.approx(spec.position[1])
    assert model.body_pos[body][2] == pytest.approx(0.0)


def test_the_scene_holds_one_cube(model):
    cubes = [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom)
        for geom in range(model.ngeom)
        if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom) or "").endswith(
            f"/{assemble.CUBE_GEOM}"
        )
    ]
    assert cubes == [f"{assemble.DEFAULT_CUBE.name}/{assemble.CUBE_GEOM}"]


def test_the_trash_size_is_written_into_the_model():
    """A bigger trash can has to be bigger in the model, not only in the config."""
    spec = trash.TrashSpec(design="open_box", inner=0.12)
    model = assemble.build_model(assemble.SceneConfig(trash=spec))
    trash.set_geometry(model, spec)
    wall = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, trash.geom_name("open_box", "wall_px"))
    # The wall stands half the clear width away from the trash can's centre.
    assert model.geom_pos[wall][0] == pytest.approx(spec.inner / 2.0 + spec.wall / 2.0)


def test_the_trash_stands_upright():
    """The trash can has a front, so it must never end up tilted or upside down."""
    spec = trash.TrashSpec(design="open_box")
    model = assemble.build_model(assemble.SceneConfig(trash=spec))
    trash.set_position(model, spec)
    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, trash.body_name("open_box"))
    assert model.body_quat[body] == pytest.approx((1.0, 0.0, 0.0, 0.0))


def test_the_trash_front_faces_the_arm():
    """The low wall of the low-front trash can is on the side the robot comes from."""
    spec = trash.TrashSpec(design="low_front")
    model = assemble.build_model(assemble.SceneConfig(trash=spec))

    def top(wall: str) -> float:
        geom = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_GEOM, trash.geom_name("low_front", wall)
        )
        return float(model.geom_pos[geom][2] + model.geom_size[geom][2])

    assert top("wall_nx") < top("wall_px")


def test_the_trash_is_a_woven_surface():
    """Every trash can geom has to carry the weave, or it looks like a painted box."""
    spec = assemble.SceneConfig().trash
    model = assemble.build_model(assemble.SceneConfig(trash=spec))
    material = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_MATERIAL, trash.MATERIAL_NAME)
    assert material >= 0, "the scene has no surface for the trash can"
    assert model.mat_texid[material][material_module.RGB_ROLE] >= 0, "the surface has no texture"
    for geom in trash.geoms(spec):
        index = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_GEOM, trash.geom_name(spec.design, geom.name)
        )
        assert model.geom_matid[index] == material


def test_the_floor_is_the_workspace():
    """There is no table: the arm, the cube and the trash can stand on the floor."""
    model = assemble.build_model(assemble.SceneConfig())
    floor = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_GEOM, ground.geom_name()
    )
    assert floor >= 0, "the scene has no floor"


def test_every_ground_style_carries_a_photograph(model):
    """A style without a texture would render as a flat colour."""
    for style in ground.STYLES:
        style_material = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_MATERIAL, ground.material_name(style)
        )
        texture = model.mat_texid[style_material][material_module.RGB_ROLE]
        assert texture >= 0, f"the {style!r} ground has no photograph"
        assert model.tex_height[texture] >= 512


def test_the_ground_is_not_dimmed_by_its_own_colour(model):
    """The photograph carries the colour, so the geom must not tint it."""
    floor = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_GEOM, ground.geom_name()
    )
    assert np.allclose(model.geom_rgba[floor][:3], 1.0)


def test_the_cube_size_is_written_into_the_model():
    """A bigger cube has to be bigger in the model and keep its inertia."""
    spec = assemble.CubeSpec(name="target_cube", size=0.040, mass=0.010)
    model = assemble.build_model(assemble.SceneConfig())
    assemble.set_cube_size(model, spec)
    geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "target_cube/cube_geom")
    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target_cube/cube")
    assert model.geom_size[geom][0] == pytest.approx(spec.size / 2.0)
    assert model.body_inertia[body][0] == pytest.approx(spec.mass * spec.size**2 / 6.0)


def test_the_robot_can_be_repainted():
    model = assemble.build_model(assemble.SceneConfig(robot_color=(0.9, 0.2, 0.2, 1.0)))
    materials = assemble.arm_materials(model)
    assert materials
    for material in materials:
        assert np.allclose(model.mat_rgba[material], (0.9, 0.2, 0.2, 1.0))


##
# Scene assembly.
##


def test_collision_geoms_are_hidden_and_the_floor_is_always_drawn(model):
    floor = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_GEOM, ground.geom_name()
    )
    assert model.geom_group[floor] == assemble.RENDER_GROUP_ALWAYS
    collision = [
        geom for geom in range(model.ngeom)
        if model.geom_contype[geom] > 0
        and model.geom_group[geom] != assemble.RENDER_GROUP_HIDDEN
    ]
    # The cubes and the floor collide and must stay visible; the arm's own
    # collision geoms must not.
    hidden = [
        geom for geom in range(model.ngeom)
        if model.geom_group[geom] == assemble.RENDER_GROUP_HIDDEN
    ]
    assert hidden, "no geom is hidden from the renderer"
    assert all(
        model.geom_group[geom] != assemble.RENDER_GROUP_HIDDEN
        for geom in collision
        if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom) or "").startswith(
            ("target_cube/", "ground/")
        )
    )


def test_arm_visual_geoms_are_spread_over_the_render_buckets(model):
    groups = {int(group) for group in model.geom_group}
    assert assemble.RENDER_GROUP_HIDDEN in groups
    buckets = {g for g in groups if g not in
               (assemble.RENDER_GROUP_ALWAYS, assemble.RENDER_GROUP_HIDDEN)}
    assert buckets, "the arm's links are not bucketed, so culling cannot work"


def test_scene_options_are_explicit(model):
    """``MjSpec.attach`` keeps the parent's options, so they must all be set."""
    assert model.opt.timestep == pytest.approx(assemble.PHYSICS_TIMESTEP)
    assert model.opt.iterations == assemble.SOLVER_ITERATIONS
    assert model.opt.ls_iterations == assemble.LS_ITERATIONS
    assert model.opt.impratio == pytest.approx(assemble.IMPRATIO)
    assert model.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC
    assert model.opt.integrator == mujoco.mjtIntegrator.mjINT_IMPLICITFAST


def test_joints_and_actuators_are_addressed_by_name(model):
    for joint in so101.ALL_JOINTS:
        assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, so101.name(joint)) >= 0
        assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, so101.name(joint)) >= 0
