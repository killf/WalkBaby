"""冒烟测试：一条穿过整个栈的路径。

场景能加载、任务能步进、符号是对的、策略能动、日志能落盘。仓库对自己的其它断言都写在
文档串和 AGENTS.md 里，这里是唯一真正跑起来的检查。
"""

from __future__ import annotations

import csv

import mujoco
import numpy as np
import pytest

from walkbaby.scene import pick_cube as scene
from walkbaby.scene import so101
from walkbaby.tasks import pick_cube
from walkbaby.tasks.pick_cube import DECIMATION
from walkbaby.tasks.pick_cube import MAX_RELATIVE_TARGET

PENALTIES = ("action_rate", "joint_pos_limits", "joint_vel_hinge")
"""惩罚项。按符号约定，它们每一个都 <= 0。"""

GRASP_POSE = np.array([0.832, 0.064, 0.596, 0.434, -1.527, so101.GRIPPER_MID])
"""一套能把立方体夹起来的手臂姿态。

夹持点落在地面附近，钳口横平，而且正对着立方体的棱面。换句话说：这套姿态里，
立方体是被两片钳口对着夹住的，不是卡在棱上。
"""


def test_the_scene_and_the_task_run():
    """场景能加载，任务能步进，符号是对的。"""
    env = pick_cube.ReachTask(seed=0, render=False)
    try:
        # 控制率：1/240 秒 x 8 = 1/30 秒，正好是 LeRobot 驱动的上限。
        assert env.model.opt.timestep * DECIMATION == pytest.approx(1.0 / 30.0)

        observation, _ = env.reset()
        assert env.observation_space.contains(observation)

        _, _, _, _, info = env.step(np.zeros(env.action_dim))
        assert set(info["rewards"]) == set(pick_cube.ReachTask.REWARD_WEIGHTS) | set(PENALTIES)
        assert set(info["causes"]) == set(pick_cube.CAUSES)
        for name in PENALTIES:
            assert info["rewards"][name] <= 0.0, f"{name} went positive"

        # 策略拿到的标量奖励 = 这个阶段的正项 + 全部惩罚项。
        _, paid, _, _, info = env.step(np.ones(env.action_dim))
        positive = info["rewards"]["search"] + info["rewards"]["reach"]
        assert paid == pytest.approx(positive + sum(info["rewards"][p] for p in PENALTIES))
        assert paid < positive, "惩罚项没有进到目标里"

        # 目标限速：照抄 LeRobot 驱动的规则，真机才跟得上，策略也才学得起来。
        before = env.data.qpos[env._joint_qpos].copy()
        env.step(np.ones(env.action_dim))
        drift = np.abs(env.data.ctrl[env._actuators] - before).max()
        assert drift <= MAX_RELATIVE_TARGET + 1e-6, "目标没有被限速"

        # actor 看不到立方体，只有 critic 看得到。
        noise_state = env.rng.bit_generator.state
        before = env._observe()["agent_pos"]
        critic_before = env.critic_state
        env.data.qpos[env._cube_qpos : env._cube_qpos + 3] += 0.05
        mujoco.mj_forward(env.model, env.data)
        env.rng.bit_generator.state = noise_state  # 只改变立方体位置，复用同一份观测噪声。
        assert np.array_equal(before, env._observe()["agent_pos"])
        assert not np.array_equal(critic_before, env.critic_state)

        # 垃圾桶装得下立方体。
        assert scene.trash_width(env.model) > scene.CubeSpec().size

        # 垃圾桶是自由刚体：它的位置随机化必须真的落在它身上，复位必须把它摆回去。
        env.randomize_scene()
        env.reset()
        mujoco.mj_forward(env.model, env.data)
        assert np.allclose(env._trash_x, env._trash.position, atol=1e-6)
        env.data.qpos[scene.trash_qpos(env.model) : scene.trash_qpos(env.model) + 3] += 0.05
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
    env = pick_cube.GraspTask(seed=0, render=False)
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
            assert env.critic_state[2] - start[2] > env.LIFT_HEIGHT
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
        env = pick_cube.ReachTask(seed=0, render=True)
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
        env = pick_cube.ReachTask(seed=0, render=True)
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
    assert rows[0]["training_stage"] == "reach"
    for row in rows:
        for name in PENALTIES:
            assert float(row[f"reward/{name}"]) <= 0.0

    with np.load(tmp_path / "instructions.npz") as saved:
        reach = saved["reach_red"]
        assert all(not np.array_equal(reach, saved[f"reach_{color}"]) for color in ("green", "blue", "yellow"))
    assert (tmp_path / "model.safetensors").is_file()
    assert (tmp_path / "config.json").is_file()


def test_scene_draw_and_reset():
    with pick_cube.ReachTask(render=False) as env:
        model = env.model
        for _ in range(100):
            friction = model.geom_friction[env._fingertips].copy()
            env.randomize_scene()
            drawn = model.geom_friction[env._fingertips].copy()
            assert not np.array_equal(drawn, friction)
            env.reset()
            assert np.array_equal(model.geom_friction[env._fingertips], drawn)
            geom = model.geom(f"cube_{env.target_color}_geom").id
            size = model.geom_size[geom]
            assert 0.0199 <= 2 * size[0] <= 0.0201
            assert env.critic_state[2] == pytest.approx(size[0])
            assert model.geom_rbound[geom] == pytest.approx(np.linalg.norm(size))
            np.testing.assert_allclose(model.geom_aabb[geom, 3:], size)
            np.testing.assert_allclose(model.bvh_aabb[model.body_bvhadr[env._target_body], 3:], size)
            assert 0.085 <= scene.trash_width(model) <= 0.095


def test_success_requires_release_in_live_bin(monkeypatch):
    with pick_cube.ReleaseTask(render=False) as env:
        trash = env.data.qpos[scene.trash_qpos(env.model) : scene.trash_qpos(env.model) + 7]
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
    expected = (("reach", "reach", 0.8), ("grasp", "lift", 0.5), ("carry", "place", 0.5), ("release", "success", 0.5))
    for stage, (name, term, threshold) in zip(pick_cube.TASKS, expected, strict=True):
        rewards = stage.REWARD_WEIGHTS.copy()
        rewards[term] *= threshold
        assert not stage.reached(rewards)
        assert stage.name == name
        assert stage.reached(stage.REWARD_WEIGHTS)


@pytest.mark.parametrize("task", pick_cube.TASKS)
def test_individual_task_uses_its_own_rules(task):
    with task(pick_cube.PickCubeConfig(target_color="red"), render=False) as env:
        assert isinstance(env, pick_cube.PickCubeEnv) and isinstance(env, pick_cube.Task)
        assert env.instruction == f"{task.name}_red"
        start = env.data.qpos.copy()
        if task is pick_cube.ReachTask:
            np.testing.assert_allclose(start[env._joint_qpos], env._home)
        elif task is pick_cube.GraspTask:
            assert not env._pinched() and env._diagnostics()["pinch_distance"] < env._cube.size
        else:
            assert env._pinched() and env.critic_state[2] > scene.trash_top(env.model)
            above_bin = np.linalg.norm(env.critic_state[:2] - env._trash_x) < scene.trash_width(env.model) / 2
            assert bool(above_bin) == (task is pick_cube.ReleaseTask)
        _, reward, _, _, info = env.step(np.zeros(env.action_dim))
        assert set(info["rewards"]) == set(task.REWARD_WEIGHTS) | set(PENALTIES)
        env.reset()
        np.testing.assert_array_equal(start, env.data.qpos)
        assert info["stage"] == task.name
        assert info["reached"] == task.reached(info["rewards"])
        assert reward == pytest.approx(sum(info["rewards"].values()))


def test_size_noise_is_relative_to_configured_cube():
    config = pick_cube.PickCubeConfig(
        cube=scene.CubeSpec(size=0.022),
        randomization=pick_cube.RandomizationConfig(cube_size_offset=(0.0001, 0.0001)),
    )
    with pick_cube.ReachTask(config, render=False) as env:
        for _ in range(3):
            env.randomize_scene()
            env.reset()
            assert env.critic_state[2] == pytest.approx(0.0221 / 2)


def test_reach_needs_visible_requested_color_and_pointing():
    # 两个目标都在画面里，机械爪只指向红色。只改指令，场景和本体观测必须不变。
    frames = []
    for color in ("red", "green"):
        with pick_cube.ReachTask(pick_cube.PickCubeConfig(target_color=color)) as env:
            data = env.data
            data.qpos[env._joint_qpos] = [0.45, -1.05, 1.05, 1.4, 0, so101.GRIPPER_MID]
            mujoco.mj_forward(env.model, data)
            pinch = data.site_xpos[env._grasp_site]
            forward = pinch - data.xpos[env._fixed_jaw]
            target = pinch + forward * ((env._cube.size / 2 - pinch[2]) / forward[2])
            for name, xy in zip(scene.COLORS, (target[:2], target[:2] + [0.04, 0], [0.20, -0.14], [0.14, -0.15]), strict=True):
                data.joint(f"cube_{name}_joint").qpos[:2] = xy
            mujoco.mj_forward(env.model, data)
            frames.append((env._observe(), data.qpos.copy(), env.model.geom_rgba.copy()))
            diagnostics = env._diagnostics()
            assert diagnostics["target_visible"]
            assert (env.rewards(env, diagnostics)["reach"] > 0.8) == (color == "red")
            if color == "red":
                # 蓝块遮住红块，即使方向完全正确也不能晋级。
                data.joint("cube_blue_joint").qpos[:3] = (target + data.cam_xpos[env._camera]) / 2
                mujoco.mj_forward(env.model, data)
                assert env.rewards(env, env._diagnostics())["reach"] == 0
    for left, right in zip(frames[0][1:], frames[1][1:], strict=True):
        np.testing.assert_array_equal(left, right)
    np.testing.assert_array_equal(frames[0][0]["agent_pos"], frames[1][0]["agent_pos"])
    np.testing.assert_allclose(frames[0][0]["pixels"]["wrist_cam"], frames[1][0]["pixels"]["wrist_cam"], atol=1)


def test_color_curriculum_and_subtask_rewards():
    curriculum = pick_cube.Curriculum(12, "grasp", None)
    rewards = {k: v for t in pick_cube.TASKS for k, v in t.REWARD_WEIGHTS.items()}
    for color in scene.COLORS:
        curriculum.reset_episode()
        curriculum.advance(color, rewards, False)
        assert curriculum.active.name == "reach"  # 四种颜色都已命中，但还没有练满 6 步。
    curriculum.advance("red", rewards, False)
    curriculum.advance("red", dict(rewards, reach=0), False)
    assert curriculum.active.name == curriculum.phase.name == "reach"
    curriculum.advance("red", rewards, False)
    assert curriculum.active.name == curriculum.phase.name == "grasp"
    for color in scene.COLORS:
        curriculum.reset_episode()
        curriculum.advance(color, dict(rewards, reach=0), False)
        assert curriculum.active.name == "reach"
        curriculum.advance(color, rewards, False)
        curriculum.advance(color, rewards, False)
        assert curriculum.active.name == "grasp"
    assert curriculum.phase.name == "grasp"

    curriculum = pick_cube.Curriculum(8, "release", "red")
    curriculum.reset_episode()
    for phase in ("reach", "grasp", "carry", "release"):
        assert curriculum.phase.name == curriculum.active.name == phase
        curriculum.advance("red", rewards, False)
        assert curriculum.active.name == phase
        curriculum.advance("red", rewards, False)
    for task in pick_cube.TASKS:
        assert task.goal[0] in task.REWARD_WEIGHTS
    assert set(pick_cube.ReachTask.REWARD_WEIGHTS) == {"search", "reach"}
    assert "approach" in pick_cube.GraspTask.REWARD_WEIGHTS
    assert "grasp" not in pick_cube.ReleaseTask.REWARD_WEIGHTS


def test_distractors_are_not_targets():
    with pick_cube.ReachTask(pick_cube.PickCubeConfig(target_color="blue"), render=False) as env:
        for _ in range(10):
            env.randomize_scene()
            env.reset()
            assert env.target_color == "blue"
            positions = np.array([env.data.body(f"cube_{color}").xpos.copy() for color in scene.COLORS])
            a, b = np.triu_indices(len(scene.COLORS), 1)
            assert np.all(np.linalg.norm(positions[a] - positions[b], axis=1) >= 2 * env._cube.size)
            np.testing.assert_allclose(env.critic_state, env.data.body("cube_blue").xpos)
            env.data.joint("cube_red_joint").qpos[:3] = [*env._trash_x, scene.trash_bottom(env.model) + env._cube.size / 2]
            mujoco.mj_forward(env.model, env.data)
            assert not env._inside_trash()
            env.reset()
            np.testing.assert_array_equal(positions, [env.data.body(f"cube_{color}").xpos for color in scene.COLORS])


def test_carry_requires_clearance_and_alignment(monkeypatch):
    with pick_cube.CarryTask(render=False) as env:
        monkeypatch.setattr(env, "_pinched", lambda: True)
        cube = env.data.qpos[env._cube_qpos : env._cube_qpos + 3]
        height = scene.trash_top(env.model) + env._cube.size / 2
        for offset, dz, ready in ((0, -0.005, False), (scene.trash_width(env.model) / 2, 0.005, False), (0, 0.005, True)):
            cube[:] = env.data.xpos[env._trash_body] + [offset, 0, height + dz]
            mujoco.mj_forward(env.model, env.data)
            assert (env.rewards(env, env._diagnostics())["place"] > 0.5) == ready


def test_training_task_scores_before_switch_and_preserves_phase_on_reset(monkeypatch):
    """旧指令拿到本步奖励，新指令只作用于下一步。复位不清掉训练进度。"""
    import gymnasium as gym

    config = pick_cube.PickCubeConfig(target_color="blue")
    curriculum = pick_cube.Curriculum(steps=4, through="release", target_color="blue")
    with gym.make(pick_cube.GYM_ID, config=config, curriculum=curriculum, render=False) as env:
        task = env.unwrapped
        env.reset()
        assert task.instruction == "reach_blue"
        # 固定视觉测量，实际走 Gym 步进、阶段计分和切换路径。
        monkeypatch.setattr(pick_cube.GraspTask, "initial", lambda self: pytest.fail("切换任务不能重置场景"))
        measured = task._diagnostics()
        measured.update(target_visible=1.0, aim_error=0.0, pinch_distance=0.0, skew=0.0)
        monkeypatch.setattr(task, "_diagnostics", lambda: measured)
        _, reward, terminated, truncated, info = env.step(np.zeros(task.action_dim))
        assert not terminated and not truncated
        assert info["stage"] == info["training_stage"] == "reach"
        assert info["phase_changed"] and task.instruction == "grasp_blue"
        assert reward == pytest.approx(sum(info["rewards"].values()))
        assert "approach" not in info["rewards"]
        _, reward, _, _, info = env.step(np.zeros(task.action_dim))
        assert info["stage"] == "grasp"
        assert reward == pytest.approx(sum(info["rewards"].values()))
        assert "reach" not in info["rewards"] and info["rewards"]["approach"] > 0
        env.reset()
        assert task.instruction == "reach_blue"
        assert task.curriculum.phase.name == "grasp"
