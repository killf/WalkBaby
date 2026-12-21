"""冒烟测试：一条穿过整个栈的路径。

场景能加载、任务能步进、符号是对的、策略能动、日志能落盘。仓库对自己的其它断言都写在
文档串和 AGENTS.md 里，这里是唯一真正跑起来的检查。
"""

from __future__ import annotations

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
        assert paid == pytest.approx(
            info["rewards"]["reach"] + sum(info["rewards"][p] for p in PENALTIES)
        )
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
        close[-1] = -1.0
        for _ in range(90):
            env.step(close)
        gripper = env._id(mujoco.mjtObj.mjOBJ_JOINT, so101.GRIPPER_JOINT)
        assert env.data.qpos[gripper] < so101.GRIPPER_RANGE[0] + 1e-3, "夹爪合不到底"

        # 摆出那套能夹住立方体的姿态，把立方体放到夹持点上，合拢。
        env.reset()
        env.data.qpos[env._joint_qpos] = GRASP_POSE
        mujoco.mj_forward(env.model, env.data)
        env.data.qpos[env._cube_qpos : env._cube_qpos + 3] = env.data.site_xpos[env._grasp_site]
        env.data.qpos[env._cube_qpos + 3 : env._cube_qpos + 7] = [1.0, 0.0, 0.0, 0.0]
        env.data.qvel[:] = 0.0
        mujoco.mj_forward(env.model, env.data)

        action = env._action_for(GRASP_POSE)
        action[-1] = -1.0
        for _ in range(150):
            env.step(action)

        rewards = env._reward_terms()
        assert rewards["grasp"] > 0.0, "夹不住立方体"
        # 立方体还在地上，抬起来之前 lift 不该给满分。
        assert rewards["lift"] < 0.3, "立方体还在地上，lift 不该给分"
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
    from walkbaby.train import TaskEncoder
    from walkbaby.train import build_policy
    from walkbaby.train import to_tensors

    try:
        env = pick_cube.PickCubeEnv(seed=0, render=True)
    except mujoco.FatalError as exc:  # 没有 GL 上下文
        pytest.skip(f"no rendering context: {exc}")
    try:
        observation, _ = env.reset()
        task = TaskEncoder().embeddings["reach"]
        state = to_tensors(observation, task, "cpu")
        state[PRIVILEGED] = torch.zeros(1, env.critic_state_dim)
        shape = {key: tuple(value.shape[1:]) for key, value in state.items()}
        policy = build_policy(shape, env.action_dim, "cpu").eval()
        moved = {**state, PRIVILEGED: torch.ones(1, env.critic_state_dim)}

        assert torch.allclose(policy.encoder_actor(state), policy.encoder_actor(moved)), (
            "actor 的编码器看到了立方体的位置"
        )
        policy.encoder_critic = PrivilegedCriticEncoder(
            policy.encoder_actor, privileged_dim=env.critic_state_dim, latent_dim=256
        )
        assert not torch.allclose(policy.encoder_critic(state), policy.encoder_critic(moved)), (
            "critic 的编码器没看到立方体的位置"
        )
    finally:
        env.close()


def test_the_training_stack_runs(tmp_path):
    """RL 栈跑在真场景上：策略能动，日志能落盘。"""
    try:
        env = pick_cube.PickCubeEnv(seed=0, render=True)
    except mujoco.FatalError as exc:  # 没有 GL 上下文
        pytest.skip(f"no rendering context: {exc}")
    env.close()

    from walkbaby.train import TaskEncoder
    from walkbaby.train import train

    train(
        steps=20,
        device="cpu",
        encoder=TaskEncoder(),
        batch_size=8,
        out=tmp_path / "policy",
        log=tmp_path / "progress.csv",
    )
    rows = (tmp_path / "progress.csv").read_text().splitlines()
    header = rows[0].split(",")
    assert header[:2] == ["step", "stage"]
    for row in rows[1:]:
        values = dict(zip(header, row.split(","), strict=True))
        for name in PENALTIES:
            assert float(values[f"reward/{name}"]) <= 0.0
