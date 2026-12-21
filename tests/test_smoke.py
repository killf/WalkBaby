"""冒烟测试：一条穿过整个栈的路径。

场景能加载、任务能步进、符号是对的、策略能动、日志能落盘。仓库对自己的其它断言都写在
文档串和 AGENTS.md 里，这里是唯一真正跑起来的检查。
"""

from __future__ import annotations

import csv

import mujoco
import numpy as np
import pytest

from walkbaby import scene
from walkbaby.scene import so101
from walkbaby.tasks import pick_cube

PENALTIES = ("action_rate", "joint_pos_limits", "joint_vel_hinge")
"""惩罚项。按符号约定，它们每一个都 <= 0。"""

GRASP_POSE = np.array([0.832, 0.064, 0.596, 0.434, -1.527, so101.GRIPPER_MID])
"""一套能把立方体夹起来的手臂姿态。

夹持点落在地面附近，钳口横平，而且正对着立方体的棱面。换句话说：这套姿态里，
立方体是被两片钳口对着夹住的，不是卡在棱上。
"""


def test_the_scene_and_the_task_run():
    """场景能加载，任务能步进，符号是对的。"""
    env = pick_cube.PickCubeEnv(seed=0, render=False, play=True)
    try:
        # 控制率：1/240 秒 x 8 = 1/30 秒，正好是 LeRobot 驱动的上限。
        assert env.model.opt.timestep * pick_cube.DECIMATION == pytest.approx(1.0 / 30.0)

        observation, _ = env.reset()
        assert env.observation_space.contains(observation)

        _, _, _, _, info = env.step(np.zeros(env.action_dim))
        assert set(info["rewards"]) == set(pick_cube.REWARD_WEIGHTS)
        assert set(info["causes"]) == set(pick_cube.CAUSES)
        for name in PENALTIES:
            assert info["rewards"][name] <= 0.0, f"{name} went positive"

        # 策略拿到的标量奖励 = 这个阶段的正项 + 全部惩罚项。
        _, _, _, _, info = env.step(np.ones(env.action_dim))
        paid = pick_cube.subtask_reward(info["rewards"], ("reach",))
        assert paid == pytest.approx(info["rewards"]["reach"] + sum(info["rewards"][p] for p in PENALTIES))
        assert paid < info["rewards"]["reach"], "惩罚项没有进到目标里"

        # 目标限速：照抄 LeRobot 驱动的规则，真机才跟得上，策略也才学得起来。
        before = env.data.qpos[env._joint_qpos].copy()
        env.step(np.ones(env.action_dim))
        drift = np.abs(env.data.ctrl[env._actuators] - before).max()
        assert drift <= pick_cube.MAX_RELATIVE_TARGET + 1e-6, "目标没有被限速"

        # actor 看不到立方体，只有 critic 看得到。
        before = env._observe()["agent_pos"]
        critic_before = env.critic_state
        env.data.qpos[env._cube_qpos : env._cube_qpos + 3] += 0.05
        mujoco.mj_forward(env.model, env.data)
        assert np.array_equal(before, env._observe()["agent_pos"])
        assert not np.array_equal(critic_before, env.critic_state)

        # 垃圾桶装得下立方体。
        assert scene.trash_width(env.model) > scene.CubeSpec().size

        # 垃圾桶是自由刚体：它的位置随机化必须真的落在它身上，复位必须把它摆回去。
        env.randomize_scene()
        env.reset()
        mujoco.mj_forward(env.model, env.data)
        assert np.allclose(env._trash_x, env._trash.position, atol=1e-6)
        env.data.qpos[env._trash_qpos : env._trash_qpos + 3] += 0.05
        mujoco.mj_forward(env.model, env.data)
        env.reset()
        mujoco.mj_forward(env.model, env.data)
        assert np.allclose(env._trash_x, env._trash.position, atol=1e-6)
    finally:
        env.close()


def test_the_gripper_can_pinch_the_cube():
    """夹爪必须合得到立方体的宽度，而且真的能把它夹住。

    这条守的是三件曾经把整个任务变成不可能的事：

    * 动作映射曾经用一把固定的尺子量所有关节，夹爪合不到立方体的宽度，手臂也
      转不过身去够立方体；
    * 立方体曾经是 30 mm，夹爪只能卡住它的棱；
    * ``lift`` 曾经把"立方体躺在地上"算成满分。
    """
    env = pick_cube.PickCubeEnv(seed=0, render=False, play=True)
    try:
        # 动作 -1 是夹爪合到底。
        env.reset()
        close = np.zeros(env.action_dim)
        gripper = so101.ALL_JOINTS.index(so101.GRIPPER_JOINT)
        close[gripper] = -1.0
        for _ in range(90):
            env.step(close)
        assert env.data.qpos[env._joint_qpos[gripper]] < so101.GRIPPER_RANGE[0] + 1e-3, "夹爪合不到底"

        # 摆出那套能夹住立方体的姿态，把立方体放到夹持点上，合拢。
        env.reset()
        env.data.qpos[env._joint_qpos] = GRASP_POSE
        mujoco.mj_forward(env.model, env.data)
        env.data.qpos[env._cube_qpos : env._cube_qpos + 3] = env.data.site_xpos[env._grasp_site]
        env.data.qpos[env._cube_qpos + 3 : env._cube_qpos + 7] = [1.0, 0.0, 0.0, 0.0]
        env.data.qvel[:] = 0.0
        mujoco.mj_forward(env.model, env.data)

        action = env._action_for(GRASP_POSE)
        action[gripper] = -1.0
        for _ in range(150):
            *_, info = env.step(action)

        rewards = info["rewards"]
        assert rewards["grasp"] > 0.0, "夹不住立方体"
        # 立方体还在地上，抬起来之前 lift 不该给满分。
        assert rewards["lift"] < 0.3, "立方体还在地上，lift 不该给分"

        # 抬起再平移，不能只在地面夹住。
        start = env.critic_state
        pose = GRASP_POSE.copy()
        pose[gripper] = so101.GRIPPER_RANGE[0]
        for joint, delta in (("shoulder_lift", -0.25), ("shoulder_pan", -0.2)):
            pose[so101.ALL_JOINTS.index(joint)] += delta
            for _ in range(60):
                _, _, terminated, truncated, info = env.step(env._action_for(pose))
                assert not terminated and not truncated
            assert info["rewards"]["grasp"] > 0
            assert env.critic_state[2] - start[2] > pick_cube.LIFT_HEIGHT
        assert np.linalg.norm((env.critic_state - start)[:2]) > 0.04
    finally:
        env.close()


def test_the_actor_cannot_see_the_cube():
    """特权观测只能进 critic。

    立方体的位置是特权信息：actor 的编码器必须对它无动于衷（否则策略会放弃看图像，
    相机就不再是承重的了），critic 的编码器必须看得到（值函数多知道一件事，估得准）。
    """
    import torch

    from walkbaby.train import PRIVILEGED
    from walkbaby.train import PrivilegedCriticEncoder
    from walkbaby.train import build_policy
    from walkbaby.train import to_tensors

    try:
        env = pick_cube.PickCubeEnv(seed=0, render=True)
    except mujoco.FatalError as exc:  # 没有 GL 上下文
        pytest.skip(f"no rendering context: {exc}")
    try:
        observation, _ = env.reset()
        task = np.zeros(512, dtype=np.float32)
        state = to_tensors(observation, task, "cpu")
        state[PRIVILEGED] = torch.zeros(1, env.critic_state_dim)
        shape = {key: tuple(value.shape[1:]) for key, value in state.items()}
        policy = build_policy(shape, env.action_dim, "cpu").eval()
        moved = {**state, PRIVILEGED: torch.ones(1, env.critic_state_dim)}

        assert torch.allclose(policy.encoder_actor(state), policy.encoder_actor(moved)), "actor 的编码器看到了立方体的位置"
        policy.encoder_critic = PrivilegedCriticEncoder(policy.encoder_actor, privileged_dim=env.critic_state_dim, latent_dim=256)
        assert not torch.allclose(policy.encoder_critic(state), policy.encoder_critic(moved)), "critic 的编码器没看到立方体的位置"
    finally:
        env.close()


def test_the_training_stack_runs(tmp_path, monkeypatch):
    """RL 栈跑在真场景上：策略能动，日志能落盘。"""
    try:
        env = pick_cube.PickCubeEnv(seed=0, render=True)
    except mujoco.FatalError as exc:  # 没有 GL 上下文
        pytest.skip(f"no rendering context: {exc}")
    env.close()

    import torch

    from walkbaby import train

    initial = {}
    build = train.build_policy

    def record_weights(*args):
        policy = build(*args)
        initial["encoder"] = [p.detach().clone() for p in policy.encoder_actor.parameters()]
        return policy

    monkeypatch.setattr(train, "build_policy", record_weights)
    path = tmp_path / "progress.csv"
    path.write_text("old run")
    policy = train.train(steps=101, device="cpu", out=tmp_path, seed=0)
    assert any(not torch.equal(a, b) for a, b in zip(initial["encoder"], policy.encoder_actor.parameters(), strict=True))
    with path.open() as file:
        rows = list(csv.DictReader(file))
    assert [row["step"] for row in rows] == ["100", "101"]
    for row in rows:
        for name in PENALTIES:
            assert float(row[f"reward/{name}"]) <= 0.0

    with np.load(tmp_path / "instructions.npz") as saved:
        reach = saved["reach"]
    loaded = train.GaussianActorPolicy.from_pretrained(tmp_path).eval()
    with train.make_scene(seed=5, play=True) as env:
        obs, _ = env.reset()
        state = train.to_tensors(obs, reach, "cpu")
        expected = train.act(policy.eval(), state, deterministic=True)
        for _ in range(2):
            np.testing.assert_allclose(train.act(loaded, state, deterministic=True), expected)

    # 零动作整回合都达不到 reach；不能因为经过 100 步就切换到 grasp。
    seen = []

    def idle(policy, state, *, deterministic):
        assert deterministic
        seen.append(state[train.TASK][0])
        return np.zeros(len(so101.ALL_JOINTS))

    monkeypatch.setattr(train, "act", idle)
    assert not train.run(tmp_path, "cpu", episodes=1, seed=5)
    assert len(seen) == env.unwrapped.max_episode_steps == 300
    assert all(torch.equal(task, torch.from_numpy(reach)) for task in seen)


def test_scene_draw_and_reset():
    with pick_cube.PickCubeEnv(render=False) as env:
        model = env.model
        geom = model.geom(scene.CUBE_GEOM).id
        for _ in range(100):
            friction = model.geom_friction[env._fingertips].copy()
            env.randomize_scene()
            drawn = model.geom_friction[env._fingertips].copy()
            assert not np.array_equal(drawn, friction)
            env.reset()
            assert np.array_equal(model.geom_friction[env._fingertips], drawn)
            size = model.geom_size[geom]
            assert 0.0199 <= 2 * size[0] <= 0.0201
            assert env.critic_state[2] == pytest.approx(size[0])
            assert model.geom_rbound[geom] == pytest.approx(np.linalg.norm(size))
            np.testing.assert_allclose(model.geom_aabb[geom, 3:], size)
            np.testing.assert_allclose(model.bvh_aabb[model.body_bvhadr[env._target_body], 3:], size)
            assert 0.085 <= scene.trash_width(model) <= 0.095


def test_success_requires_release_in_live_bin(monkeypatch):
    with pick_cube.PickCubeEnv(render=False) as env:
        trash = env.data.qpos[env._trash_qpos : env._trash_qpos + 7]
        cube = env.data.qpos[env._cube_qpos : env._cube_qpos + 3]
        cube[:] = [*trash[:2], scene.trash_bottom(env.model) + env._cube.size / 2]
        mujoco.mj_forward(env.model, env.data)
        assert env._inside_trash()
        monkeypatch.setattr(env, "_pinched", lambda: True)
        _, _, terminated, _, info = env.step_idle()
        assert not terminated and not info["rewards"]["success"]
        monkeypatch.setattr(env, "_pinched", lambda: False)
        _, _, terminated, _, info = env.step_idle()
        assert terminated and info["causes"]["success"] and info["rewards"]["success"]

        trash[2] = 0.1
        mujoco.mj_forward(env.model, env.data)
        assert not env._inside_trash()
        trash[2] = 0
        trash[3:] = [np.cos(np.pi / 8), 0, 0, np.sin(np.pi / 8)]
        cube[:2] = trash[:2] + scene.trash_width(env.model) * 0.4
        mujoco.mj_forward(env.model, env.data)
        assert not env._inside_trash()
        trash[3:] = [np.sqrt(0.5), np.sqrt(0.5), 0, 0]
        mujoco.mj_forward(env.model, env.data)
        cube[:] = trash[:3] + env._trash_rotation[:, 2] * 0.02
        mujoco.mj_forward(env.model, env.data)
        assert not env._inside_trash()


def test_stage_advances_only_on_its_own_weighted_term():
    from walkbaby.train import Stage

    stage = Stage()
    for name, term, threshold in (("reach", "reach", 0.8), ("grasp", "lift", 0.5), ("carry", "place", 0.5), ("release", "success", 0.5)):
        rewards = pick_cube.REWARD_WEIGHTS.copy()
        rewards[term] *= threshold
        assert not stage.advance(rewards)
        assert stage.name == name
        assert stage.advance(pick_cube.REWARD_WEIGHTS)
    assert stage.name == "release"


def test_size_noise_is_relative_to_configured_cube():
    config = pick_cube.PickCubeConfig(
        cube=scene.CubeSpec(size=0.022),
        randomization=pick_cube.RandomizationConfig(cube_size_offset=(0.0001, 0.0001)),
    )
    with pick_cube.PickCubeEnv(config, render=False) as env:
        for _ in range(3):
            env.randomize_scene()
            env.reset()
            assert env.critic_state[2] == pytest.approx(0.0221 / 2)
