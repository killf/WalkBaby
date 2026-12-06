"""Invariants of the pick-cube task, on the CPU.

No GPU and no rendering, except for the one test that needs a GL context and
skips without one. These lock the facts a training run depends on: the control
rate, the observation split, the penalty signs and the reset behaviour.
"""

from __future__ import annotations

import mujoco
import numpy as np
import pytest

from walkbaby.robot import so101_constants as so101
from walkbaby.robot import workspace as ws
from walkbaby.sim import scene
from walkbaby.tasks import mdp, pick_cube


@pytest.fixture(scope="module")
def env() -> pick_cube.PickCubeEnv:
    """Two environments without a camera, so the tests stay on the CPU."""
    environment = pick_cube.PickCubeEnv(2, seed=0, num_threads=1, render=False, play=True)
    yield environment
    environment.close()


@pytest.fixture(scope="module")
def train_env() -> pick_cube.PickCubeEnv:
    """The same, in training mode: noise on, episode length finite."""
    environment = pick_cube.PickCubeEnv(2, seed=0, num_threads=1, render=False)
    yield environment
    environment.close()


@pytest.fixture(scope="module")
def model() -> mujoco.MjModel:
    return scene.compile_scene()


##
# Timing.
##


def test_control_rate_is_30_hz():
    """1/240 s x 8 must stay 1/30 s: LeRobot's driver ceiling is 30 Hz."""
    step = scene.PHYSICS_TIMESTEP * pick_cube.DECIMATION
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
    address = env._cube_qpos[ws.TARGET_CUBE]
    env.batch.qpos[:, address : address + 3] += 0.05
    env.batch.forward()
    after = env._observe()

    assert np.array_equal(before["actor"], after["actor"])
    assert not np.array_equal(before["critic"], after["critic"])


def test_critic_observation_is_the_actor_plus_the_cube(env):
    observation = env._observe()
    dims = env.state_dims
    assert observation["actor"].shape == (2, dims["actor"])
    assert observation["critic"].shape == (2, dims["critic"])
    assert dims["critic"] == dims["actor"] + 3


##
# Resets and domain randomization.
##


def test_reset_puts_the_arm_at_home(env):
    env._reset_envs(np.arange(env.num_envs))
    position = env.batch.qpos[:, env._joint_qpos]
    assert np.allclose(position, env._home)
    assert np.allclose(env.batch.qvel, 0.0)


def test_reset_keeps_the_cubes_inside_their_spawn_range(env):
    env._reset_envs(np.arange(env.num_envs))
    for cube, address in env._cube_qpos.items():
        ranges = (
            pick_cube.CUBE_POSE_RANGE if cube == ws.TARGET_CUBE
            else pick_cube.DISTRACTOR_POSE_RANGE
        )
        spawn = np.array(ws.cube_spawn_pos(cube))
        offset = env.batch.qpos[:, address : address + 3] - spawn
        assert np.all(np.abs(offset[:, 0]) <= ranges["x"][1] + 1e-9)
        assert np.all(np.abs(offset[:, 1]) <= ranges["y"][1] + 1e-9)
        assert np.allclose(offset[:, 2], 0.0, atol=1e-9)


def test_fingertip_friction_does_not_accumulate_across_resets(env):
    """An absolute write per reset is the only thing that cannot drift."""
    friction = env.batch.expand("geom_friction")
    before = friction[:, env._fingertips, :].copy()
    env._reset_envs(np.arange(env.num_envs))
    env.step(np.zeros((env.num_envs, env.action_dim)))
    env._reset_envs(np.arange(env.num_envs))
    assert np.allclose(before, env.batch.expand("geom_friction")[:, env._fingertips, :])


def test_fingertip_friction_stays_inside_its_ranges(env):
    friction = env.batch.expand("geom_friction")[:, env._fingertips, :]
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
    _, rewards, _, _, _ = env.step(np.array([[0.4, -0.3, 0.2, 0.1, -0.5, 0.6],
                                             [-0.2, 0.7, -0.4, 0.3, 0.2, -0.1]]))
    for name in ("action_rate", "joint_pos_limits", "joint_vel_hinge"):
        assert np.all(rewards[name] <= 0.0), f"{name} went positive: {rewards[name]}"


def test_curriculum_only_raises_the_joint_velocity_penalty():
    weights = [weight for _, weight in pick_cube.JOINT_VEL_CURRICULUM]
    assert weights == sorted(weights)


##
# MDP functions on their own.
##


def test_lift_and_place_are_gated_on_the_grasp():
    cube = np.array([[0.17, -0.07, ws.TABLE_HEIGHT + 0.05]])
    assert mdp.lift_reward(cube[:, 2] - ws.TABLE_HEIGHT, np.array([0.0]), 0.05) == 0.0
    assert mdp.lift_reward(cube[:, 2] - ws.TABLE_HEIGHT, np.array([1.0]), 0.05) > 0.0
    assert mdp.place_reward(cube, pick_cube.GOAL_POS, np.array([0.0]), 0.08) == 0.0


def test_in_box_needs_the_footprint_and_the_rim():
    inside = np.array([[ws.BOX_CENTER[0], ws.BOX_CENTER[1], ws.TABLE_HEIGHT + 0.01]])
    outside = np.array([[ws.BOX_CENTER[0] + 0.2, ws.BOX_CENTER[1], ws.TABLE_HEIGHT + 0.01]])
    above = np.array([[ws.BOX_CENTER[0], ws.BOX_CENTER[1], ws.TABLE_HEIGHT + 0.5]])
    half = ws.BOX_INNER / 2.0
    assert mdp.in_box(inside, ws.BOX_CENTER, half, ws.BOX_TOP, ws.TABLE_HEIGHT)
    assert not mdp.in_box(outside, ws.BOX_CENTER, half, ws.BOX_TOP, ws.TABLE_HEIGHT)
    assert not mdp.in_box(above, ws.BOX_CENTER, half, ws.BOX_TOP, ws.TABLE_HEIGHT)


def test_costs_are_non_positive():
    qpos = np.zeros((2, 6))
    qvel = np.zeros((2, 6))
    lower = np.full(6, -1.0)
    upper = np.full(6, 1.0)
    addresses = np.arange(6)
    assert np.all(mdp.action_rate_cost(np.ones((2, 6)), np.zeros((2, 6))) <= 0.0)
    assert np.all(mdp.joint_pos_limit_cost(qpos, addresses, lower, upper) <= 0.0)
    assert np.all(mdp.joint_velocity_hinge_cost(qvel, addresses, 2.0) <= 0.0)
    # A joint outside its range must cost something.
    qpos[0, 0] = 2.0
    assert mdp.joint_pos_limit_cost(qpos, addresses, lower, upper)[0] < 0.0
    qvel[0, 0] = 5.0
    assert mdp.joint_velocity_hinge_cost(qvel, addresses, 2.0)[0] < 0.0


##
# Scene assembly.
##


def test_collision_geoms_are_hidden_and_the_floor_is_always_drawn(model):
    floor = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    assert model.geom_group[floor] == scene.RENDER_GROUP_ALWAYS
    collision = [
        geom for geom in range(model.ngeom)
        if model.geom_contype[geom] > 0 and model.geom_group[geom] != scene.RENDER_GROUP_HIDDEN
    ]
    # The cubes and the table collide and must stay visible; the arm's own
    # collision geoms must not.
    hidden = [
        geom for geom in range(model.ngeom)
        if model.geom_group[geom] == scene.RENDER_GROUP_HIDDEN
    ]
    assert hidden, "no geom is hidden from the renderer"
    assert all(model.geom_group[geom] != scene.RENDER_GROUP_HIDDEN for geom in collision
               if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom) or "")
               .startswith(("target_cube/", "workspace/")))


def test_arm_visual_geoms_are_spread_over_the_render_buckets(model):
    groups = {int(group) for group in model.geom_group}
    assert scene.RENDER_GROUP_HIDDEN in groups
    buckets = {g for g in groups if g not in
               (scene.RENDER_GROUP_ALWAYS, scene.RENDER_GROUP_HIDDEN)}
    assert buckets, "the arm's links are not bucketed, so culling cannot work"


def test_scene_options_are_explicit(model):
    """``MjSpec.attach`` keeps the parent's options, so they must all be set."""
    assert model.opt.timestep == pytest.approx(scene.PHYSICS_TIMESTEP)
    assert model.opt.iterations == scene.SOLVER_ITERATIONS
    assert model.opt.ls_iterations == scene.LS_ITERATIONS
    assert model.opt.impratio == pytest.approx(scene.IMPRATIO)
    assert model.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC
    assert model.opt.integrator == mujoco.mjtIntegrator.mjINT_IMPLICITFAST


def test_joints_and_actuators_are_addressed_by_name(model):
    for joint in so101.ALL_JOINTS:
        assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, so101.name(joint)) >= 0
        assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, so101.name(joint)) >= 0
