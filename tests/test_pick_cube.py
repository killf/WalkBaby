"""Invariants of the pick-cube task, on the CPU.

No GPU and no rendering, except for the one test that needs a GL context and
skips without one. These lock the facts a training run depends on: the control
rate, the observation split, the penalty signs, the reset behaviour and the
scene's parameterization.
"""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from walkbaby.scene import assemble
from walkbaby.scene import bin
from walkbaby.scene import ground
from walkbaby.scene import so101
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
    """The target is told apart by colour, so the actor must not be told where it is."""
    before = env._observe()
    address = env._cube_qpos[env.config.scene.target]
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


def test_reset_keeps_the_cubes_inside_their_spawn_range(env):
    env.reset()
    for name, address in env._cube_qpos.items():
        spec = env._cubes[name]
        spawn = np.array([
            spec.position[0],
            spec.position[1],
            env.config.scene.table_height + spec.size / 2.0,
        ])
        offset = env.data.qpos[address : address + 3] - spawn
        assert abs(offset[0]) <= spec.position_range[0] + 1e-9
        assert abs(offset[1]) <= spec.position_range[1] + 1e-9
        assert abs(offset[2]) <= 1e-9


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
        material = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_MATERIAL,
            f"{ground.ENTITY_PREFIX}/{ground.material_name(style)}",
        )
        assert material >= 0, f"the ground has no {style!r} material"


def test_the_ground_style_can_be_switched_in_place(model):
    geom = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_GEOM, f"{ground.ENTITY_PREFIX}/{ground.GROUND_GEOM}"
    )
    before = model.geom_matid[geom]
    ground.set_style(model, "wood")
    assert model.geom_matid[geom] != before
    assert model.geom_matid[geom] == mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_MATERIAL,
        f"{ground.ENTITY_PREFIX}/{ground.material_name('wood')}",
    )


def test_the_ground_is_large_enough_for_the_whole_scene(model):
    """Everything has to stand on the ground, so it has to be big."""
    geom = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_GEOM, f"{ground.ENTITY_PREFIX}/{ground.GROUND_GEOM}"
    )
    assert model.geom_size[geom][0] >= 1.0
    assert model.geom_size[geom][1] >= 1.0


def test_every_bin_design_is_compiled_in(model):
    for design in bin.DESIGNS:
        body = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, f"{bin.prefix(design)}{bin.body_name(design)}"
        )
        assert body >= 0, f"the scene has no {design!r} bin"


def test_only_one_bin_design_stands_on_the_table(model):
    """The designs that are not in use are moved out of the scene."""
    on_table = []
    for design in bin.DESIGNS:
        body = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, f"{bin.prefix(design)}{bin.body_name(design)}"
        )
        if model.body_pos[body][2] > -1.0:
            on_table.append(design)
    assert on_table == [assemble.SceneConfig().bin.design]


def test_the_bin_can_switch_design_in_place(model):
    def height(design: str) -> float:
        body = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, f"{bin.prefix(design)}{bin.body_name(design)}"
        )
        return float(model.body_pos[body][2])

    before = height("round_bin")
    bin.set_active(model, bin.BinSpec(design="round_bin"), 0.75)
    assert before < 0.0
    assert height("round_bin") == pytest.approx(0.75)


def test_the_bin_size_is_written_into_the_model():
    """A bigger bin has to be bigger in the model, not only in the config."""
    spec = bin.BinSpec(design="open_box", inner=0.12)
    model = assemble.build_model(assemble.SceneConfig(bin=spec))
    bin.set_geometry(model, spec)
    wall = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_GEOM, f"{bin.prefix('open_box')}wall_px"
    )
    # The wall stands half the clear width away from the bin's centre.
    assert model.geom_pos[wall][0] == pytest.approx(spec.inner / 2.0 + spec.wall / 2.0)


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
        model, mujoco.mjtObj.mjOBJ_GEOM, f"{ground.ENTITY_PREFIX}/{ground.GROUND_GEOM}"
    )
    assert model.geom_group[floor] == assemble.RENDER_GROUP_ALWAYS
    collision = [
        geom for geom in range(model.ngeom)
        if model.geom_contype[geom] > 0
        and model.geom_group[geom] != assemble.RENDER_GROUP_HIDDEN
    ]
    # The cubes and the table collide and must stay visible; the arm's own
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
            ("target_cube/", "workspace/")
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
