from itertools import combinations

import mujoco
import numpy as np
import pytest

from walkbaby.scene.pick_cube import trash_workspace_mask
from walkbaby.scene.pick_cube import workspace_mask
from walkbaby.tasks.pick_cube import PickCubeEnv
from walkbaby.tasks.pick_cube import PickCubeReward


@pytest.fixture(autouse=True)
def disable_renderer(monkeypatch):
    monkeypatch.setattr("mujoco.Renderer", lambda *args, **kwargs: None)


def test_joint_deltas_accumulate_hold_and_reset():
    with PickCubeEnv(delta_rad=0.1) as env:
        env.reset(seed=4)
        origin = np.array([0, -0.5, 0.2, 1.5, 0, 0.3])
        env.d.qpos[:6] = env.d.ctrl[:] = origin
        env.initialize(env.spec)
        action = np.array([0.5, -1, 0, -0.2, 1, 0.25])
        env.step(action)
        env.step(action)
        expected = origin + 0.2 * action
        np.testing.assert_allclose(env.d.ctrl, expected)
        env.step(np.zeros(6))
        np.testing.assert_allclose(env.d.ctrl, expected)
        env.reset(seed=4)
        env.step(np.zeros(6))
        np.testing.assert_allclose(env.d.ctrl, np.zeros(6))


def test_joint_deltas_clip_and_reverse_without_windup():
    with PickCubeEnv(delta_rad=0.1) as env:
        env.reset(seed=3)
        low = np.maximum(env.m.jnt_range[:6, 0], env.m.actuator_ctrlrange[:, 0])
        high = np.minimum(env.m.jnt_range[:6, 1], env.m.actuator_ctrlrange[:, 1])
        direction = np.array([1, -1, 1, -1, 1, -1])
        limits = np.where(direction > 0, high, low)
        env.d.ctrl[:] = limits - 0.02 * direction
        env.step(direction)
        env.step(direction)
        np.testing.assert_allclose(env.d.ctrl, limits)
        env.step(-2 * direction)
        np.testing.assert_allclose(env.d.ctrl, limits - 0.1 * direction)


@pytest.mark.parametrize("delta_rad", [0, -0.1, float("nan"), float("inf")])
def test_invalid_delta_rad(delta_rad):
    with pytest.raises(ValueError, match="delta_rad"):
        PickCubeEnv(delta_rad=delta_rad)


def test_observation_only_contains_joints():
    env = PickCubeEnv()
    obs, _ = env.reset(seed=4)
    assert set(obs) == set(env.observation_space.spaces) == {"qpos", "qvel"}
    assert env.observation_space.contains(obs)
    assert obs["qpos"].shape == obs["qvel"].shape == (6,)
    assert not np.shares_memory(obs["qpos"], env.d.qpos)
    assert not np.shares_memory(obs["qvel"], env.d.qvel)
    obs, *_ = env.step(np.zeros(6))
    assert set(obs) == {"qpos", "qvel"}
    assert env.observation_space.contains(obs)
    assert env.target_color in env.cubes


def test_renderer_reuses_context_with_current_scene(monkeypatch):
    class Renderer:
        def __init__(self, model, **kwargs):
            self.scene = mujoco.MjvScene(model, maxgeom=1000)
            self.closed = False

        def render(self):
            return {g.objid: g.pos.copy() for g in self.scene.geoms[:self.scene.ngeom]
                    if g.objtype == mujoco.mjtObj.mjOBJ_GEOM}

        def close(self):
            self.closed = True

    monkeypatch.setattr(mujoco, "Renderer", Renderer)
    with PickCubeEnv() as env:
        env.reset(seed=3)
        renderer = env.r
        assert len(env.cubes) == 1
        env.reset(seed=4)
        assert env.r is renderer and len(env.cubes) == 4
        positions = env.render()
        for cube in env.cubes:
            geom = env.d.geom(f"{cube}_geom")
            np.testing.assert_allclose(positions[geom.id], geom.xpos, atol=1e-6)
    assert renderer.closed
    env.close()


def test_layout():
    env = PickCubeEnv()
    spec = env.spec.copy()
    env.cubes = ["cube"]
    for i in range(3):
        name = f"extra_cube_{i}"
        spec.worldbody.add_body(name=name).add_geom(spec.find_default("task_cube"))
        env.cubes.append(name)

    def layout(seed):
        env.rng = np.random.default_rng(seed)
        result = env._layout(spec)
        return np.array([np.r_[result.body(name).pos, result.body(name).quat] for name in ["trash", *env.cubes]])

    # 桶沿外侧距中心 51 mm，立方体半边长 10 mm。
    radii = np.array([0.051, 0.01, 0.01, 0.01, 0.01]) * np.sqrt(2)
    first = layout(0)
    assert np.all(first[:, 3] != layout(1)[:, 3])
    assert len(np.unique(first[:, 3])) == 5
    np.testing.assert_array_equal(first, layout(0))

    for seed in range(100):
        positions = layout(seed)
        np.testing.assert_allclose(np.linalg.norm(positions[:, 3:], axis=1), 1)
        assert np.all(positions[:, 4:6] == 0)
        xy = positions[:, :2]
        x, y = np.rint(xy * 1000).astype(int).T
        assert trash_workspace_mask()[x[0], y[0] + 450]
        assert workspace_mask()[x[1:], y[1:] + 450].all()
        np.testing.assert_allclose(positions[:, 2], [0, 0.01, 0.01, 0.01, 0.01])
        assert np.all(xy - radii[:, None] >= [0.15, -0.2])
        assert np.all(xy + radii[:, None] <= [0.32, 0.2])
        for i, j in combinations(range(len(positions)), 2):
            assert np.linalg.norm(xy[i] - xy[j]) >= radii[i] + radii[j] + 0.01


def move_gripper(env, opening, distance, clearance=0., target=None, pitch=None):
    # 1. 转向目标，设置夹爪俯角
    cube = env.d.joint(f"{env.target_color}_joint").qpos
    if target is None:
        target = cube[:3]
    x, y, _ = target - env.spec.body("shoulder").pos
    # 远端减小俯角，避免腕关节超限。
    if pitch is None:
        pitch = 1.4 if np.hypot(x, y) <= 0.28 else (1.15 if clearance else 1.251)
    q = env.d.qpos[:6]
    q[:] = (-np.arctan2(y, x), -0.4, 0.5, pitch - 0.1, 0, opening)

    # 2. 夹持时立方体随夹爪倾斜，用竖直方向的投影计算中心高度
    gripper = env.d.body("gripper")
    if clearance:
        mujoco.mj_fwdPosition(env.m, env.d)
        size = env.m.geom(f"{env.target_color}_geom").size
        target[2] = clearance + np.abs(gripper.xmat.reshape(3, 3)[2]) @ size

    # 3. 沿夹爪方向，以两指尖中点为基准求解关节角度
    fixed = env.d.geom("fixed_jaw_sph_tip1")
    moving = env.d.geom("moving_jaw_sph_tip1")
    frame = env.d.site("gripper_frame")
    jac = np.zeros((3, env.m.nv))
    for _ in range(8):
        mujoco.mj_fwdPosition(env.m, env.d)
        tip = (fixed.xpos + moving.xpos) / 2
        point = tip + distance * frame.xmat.reshape(3, 3)[:, 0]
        delta = target - point
        if np.linalg.norm(delta) < 1e-5:
            break

        # 肩、肘、腕的俯仰角之和保持不变
        mujoco.mj_jac(env.m, env.d, jac, None, point, gripper.id)
        jac[:, 1:3] -= jac[:, 3:4]
        q[:3] += np.linalg.solve(jac[:, :3], delta)
        q[3] = pitch - q[1] - q[2]

    if clearance:
        mujoco.mj_fwdPosition(env.m, env.d)
        cube[3:] = gripper.xquat
    env.d.ctrl[:] = q


def test_find_cube_occlusion():
    env = PickCubeEnv()
    env.reset(seed=4)
    move_gripper(env, opening=env.m.joint("gripper").range[0], distance=0.03)
    mujoco.mj_forward(env.m, env.d)

    # 用桶底挡住相机，即使夹爪位置正确也不能获得成功奖励。
    trash = env.d.joint(env.m.body("trash").jntadr[0]).qpos
    trash[:3] = (env.d.cam("wrist_cam").xpos + env.d.body(env.target_color).xpos) / 2
    mujoco.mj_forward(env.m, env.d)
    env.current_step += 1
    assert env.reward() == 0 and env.task_reward._last_seen is None
    assert not env.is_terminal()


def test_pick_cube_out_of_reach():
    env = PickCubeEnv()
    for x, y in [(0.39, 0), (0.3, 0.25), (0.3, -0.25), (-0.1, 0), (0.2, -0.5)]:
        env.reset(seed=4)
        other = next(name for name in env.cubes if name != env.target_color)
        env.d.joint(f"{other}_joint").qpos[:2] = [0.4, 0]
        target = env.d.joint(f"{env.target_color}_joint").qpos
        target[:2] = [0.21, 0.04]
        mujoco.mj_forward(env.m, env.d)
        assert env.reward() >= 0 and not env.is_terminal()

        previous = env.task_reward.total_reward
        target[:2] = [x, y]
        _, reward, terminated, truncated, _ = env.step(np.zeros(6))
        assert terminated and not truncated
        assert env.task_reward.end_reason == "cube_out_of_reach"
        assert reward == pytest.approx(-1.0)
        assert env.task_reward.total_reward == pytest.approx(previous + reward)
        assert env.reward() == 0
    env.reset(seed=4)
    assert env.task_reward.total_reward == 0 and not env.is_terminal()
    assert env.task_reward.end_reason is None


def test_workspace_mask():
    mask = workspace_mask()
    assert mask.shape == (451, 901) and mask.dtype == np.bool_
    assert not mask.flags.writeable
    trash = trash_workspace_mask()
    assert trash.shape == mask.shape and trash.dtype == np.bool_
    assert not trash.flags.writeable and not np.array_equal(mask, trash)
    env = PickCubeEnv()
    env.reset(seed=4)

    # 原扇形边界之外的可达点不应受到惩罚。
    target = env.d.joint(f"{env.target_color}_joint").qpos
    edge = np.flatnonzero(mask[:, 450])[-1]
    for x, y in [(305, 0), (165, 180), (165, -180), (350, 0), (edge + 2, 0)]:
        target[:2] = x / 1000, y / 1000
        mujoco.mj_fwdPosition(env.m, env.d)
        env.current_step += 1
        assert env.reward() >= 0 and not env.is_terminal()
    target[0] = (edge + 3) / 1000
    mujoco.mj_fwdPosition(env.m, env.d)
    env.current_step += 1
    assert env.reward() == -1 and env.is_terminal()


def test_grasp_cube_wrong_color():
    env = PickCubeEnv()
    env.reset(seed=4)
    move_gripper(env, opening=0.06, distance=-0.007, clearance=0.06)
    # 保持目标颜色不变，把另一个方块换到两指之间。
    other = next(name for name in env.cubes if name != env.target_color)
    target = env.d.joint(f"{env.target_color}_joint").qpos
    wrong = env.d.joint(f"{other}_joint").qpos
    target[:], wrong[:] = wrong.copy(), target.copy()
    low, high = env.m.jnt_range[:6].T
    action = 2 * (env.d.ctrl - low) / (high - low) - 1
    for i in range(5):
        _, reward, done, _, _ = env.step(action)
        assert env.d.body(other).xpos[2] > 0.06
        assert not done
        assert env.task_reward.stage == "wrong_grasp"
        assert env.task_reward.abnormal_cost == 0.5
        assert reward == pytest.approx(-0.5 if i == 0 else 0)
    action[5] = 2 * (0.45 - low[5]) / (high[5] - low[5]) - 1
    reward = env.step(action)[1]
    assert env.task_reward.abnormal_cost == 0.5 and reward == env.task_reward.progress
    assert not env.task_reward._wrong_grasp


def grasp_target(env):
    move_gripper(env, opening=0.06, distance=-0.007, clearance=0.06)
    low, high = env.m.jnt_range[:6].T
    action = 2 * (env.d.ctrl - low) / (high - low) - 1
    for _ in range(3):
        env.step(action)
    assert env.task_reward.progress == 3
    return action


def test_release_and_fall_over_bin():
    env = PickCubeEnv()
    env.reset(seed=4)
    grasp_target(env)
    reward = env.task_reward
    joint = env.d.joint(f"{env.target_color}_joint")
    cube = env.d.geom(f"{env.target_color}_geom")
    joint.qvel[:] = 0
    opened = reward._grip_gap + 0.02
    assert reward._placement(cube, opened, cube.xpos) is False

    joint.qpos[:3] = env.d.body("trash").xpos + [0, 0, reward._rim_height + 0.06]
    mujoco.mj_forward(env.m, env.d)
    assert reward._placement(cube, reward._grip_gap + 0.001, cube.xpos) is False
    assert reward._placement(cube, opened, cube.xpos)
    assert reward._placement(cube, opened, cube.xpos + [0.15, 0, 0]) is False
    for speed in ([0.2, 0, 0], [0, 0, 1]):
        joint.qvel[:3] = speed
        assert not reward._placement(cube, opened, cube.xpos)
    # 已经松爪、沿桶口下落时继续等落底，不能因竖直速度大就判定掉落。
    joint.qvel[:3] = [0, 0, -1]
    assert reward._placement(cube, opened, cube.xpos)
    joint.qvel[:] = 0
    env.d.joint("trash_joint").qvel[0] = 0.8
    assert not reward._placement(cube, opened, cube.xpos)


@pytest.mark.parametrize("stack", [False, True])
def test_bin_support_and_wrong_color_penalty(stack):
    env = PickCubeEnv()
    env.reset(seed=4)
    action = grasp_target(env)
    trash = env.d.body("trash")
    other = next(name for name in env.cubes if name != env.target_color)
    wrong = env.d.joint(f"{other}_joint")
    target = env.d.joint(f"{env.target_color}_joint")
    wrong.qpos[:3] = trash.xpos + [0, 0, 0.014]
    offset = [0, 0, 0.034] if stack else [0.027, 0, 0.014]
    target.qpos[:3] = trash.xpos + trash.xmat.reshape(3, 3) @ offset
    for joint in (wrong, target):
        joint.qpos[3:] = trash.xquat
        joint.qvel[:] = 0
    for _ in range(25):
        if env.step(action)[2]:
            break
    assert env.is_terminal()
    assert env.task_reward.total_reward == pytest.approx(7 - 1)


def test_unreachable_stack():
    env = PickCubeEnv()
    env.reset(seed=4)
    other = next(name for name in env.cubes if name != env.target_color)
    for name, z in [(other, 0.01), (env.target_color, 0.03)]:
        env.d.joint(f"{name}_joint").qpos[:] = [0.5, 0, z, 1, 0, 0, 0]
    _, reward, done, _, _ = env.step(np.zeros(6))
    assert done and reward == pytest.approx(-1.0) and env.reward() == 0


def test_grasp_multiple_cubes():
    env = PickCubeEnv()
    env.reset(seed=4)
    move_gripper(env, 0.31, -0.007, clearance=0.06)
    mujoco.mj_forward(env.m, env.d)
    other = next(name for name in env.cubes if name != env.target_color)
    target = env.d.joint(f"{env.target_color}_joint").qpos
    wrong = env.d.joint(f"{other}_joint").qpos
    wrong[:] = target
    axis = env.d.site("gripper_frame").xmat.reshape(3, 3)[:, 2]
    target[:3] += 0.00999 * axis
    wrong[:3] -= 0.00999 * axis
    mujoco.mj_forward(env.m, env.d)
    env.current_step += 1
    assert env.reward() == -0.5
    low, high = env.m.jnt_range[:6].T
    action = 2 * (env.d.ctrl - low) / (high - low) - 1
    for _ in range(4):
        assert env.step(action)[1] == pytest.approx(0)
        assert env.task_reward._last_grasp is None


def test_place_cube_near_inner_wall():
    env = PickCubeEnv()
    env.reset(seed=4)
    action = grasp_target(env)
    trash = env.d.body("trash")
    cube = env.d.joint(f"{env.target_color}_joint").qpos
    # 方块外侧距桶中心 44 mm，已在桶沿下方，距内壁还有 1 mm。
    cube[:3] = trash.xpos + trash.xmat.reshape(3, 3) @ [0.034, 0, 0.014]
    cube[3:] = trash.xquat
    env.d.joint(f"{env.target_color}_joint").qvel[:] = 0
    for i in range(15):
        if env.step(action)[2]:
            assert i >= 4
            break
    assert env.is_terminal() and env.task_reward.total_reward == 7


def test_airborne_cube_outside_mask():
    env = PickCubeEnv()
    env.reset(seed=4)
    cube = env.d.joint(f"{env.target_color}_joint").qpos
    cube[:] = [0.4, 0, 0.1, 1, 0, 0, 0]
    mujoco.mj_forward(env.m, env.d)
    assert env.reward() >= 0 and not env.is_terminal()
    cube[2] = 0.01199
    env.d.joint(f"{env.target_color}_joint").qvel[2] = 0.4
    mujoco.mj_forward(env.m, env.d)
    assert env.reward() == 0 and not env.is_terminal()
    env.d.joint(f"{env.target_color}_joint").qvel[2] = 0
    cube[2] = 0.0099
    mujoco.mj_forward(env.m, env.d)
    env.current_step += 1
    assert env.reward() == -1 and env.is_terminal()
    assert env.reward() == 0


def test_trash_out_of_reach():
    env = PickCubeEnv()
    env.reset(seed=4)
    trash = env.d.joint("trash_joint").qpos
    trash[:3] = [0.65, 0, 0.1]
    mujoco.mj_forward(env.m, env.d)
    assert env.reward() == 0 and not env.is_terminal()
    trash[2] = 0
    mujoco.mj_forward(env.m, env.d)
    env.current_step += 1
    assert env.reward() == -1 and env.is_terminal()
    assert env.task_reward.end_reason == "trash_out_of_reach"
    assert env.reward() == 0


def test_ungrasped_cube_in_bin():
    env = PickCubeEnv()
    env.reset(seed=4)
    cube = env.d.joint(f"{env.target_color}_joint").qpos
    cube[:3] = env.d.body("trash").xpos + [0, 0, 0.08]
    low, high = env.m.jnt_range[:6].T
    action = 2 * (env.d.ctrl - low) / (high - low) - 1
    for _ in range(30):
        assert not env.step(action)[2]
    assert cube[2] < 0.02 and env.task_reward.total_reward < 2


def test_timeout_after_grasp():
    env = PickCubeEnv(max_steps=4)
    env.reset(seed=4)
    action = grasp_target(env)
    ref = PickCubeEnv()
    ref.reset(seed=4)
    grasp_target(ref)
    expected = ref.step(action)[1]
    _, reward, done, truncated, _ = env.step(action)
    assert truncated and not done
    assert env.task_reward.end_reason == "timeout"
    assert reward == pytest.approx(expected)
    assert env.task_reward.total_reward == pytest.approx(ref.task_reward.total_reward)
    assert env.reward() == 0


def test_place_cube_tilt(monkeypatch):
    env = PickCubeEnv()
    env.reset(seed=0)
    low, high = env.m.jnt_range[:6].T
    action = 2 * (env.d.ctrl - low) / (high - low) - 1
    trash = env.d.joint("trash_joint").qpos

    # 轻微倾斜后让桶自然回正。
    angle = np.deg2rad(15)
    trash[2] = 0.049 * np.sin(angle)
    trash[3:] = [np.cos(angle / 2), np.sin(angle / 2), 0, 0]
    mujoco.mj_forward(env.m, env.d)
    assert env.reward() == 0 and not env.is_terminal()
    for _ in range(10):
        assert not env.step(action)[2]
    assert env.d.body("trash").xmat[8] > 0.99

    # 固定倾倒姿态，检查短时倾倒、恢复后重新计时和一次性扣分。
    monkeypatch.setattr("mujoco.mj_step", lambda *args: None)
    trash[3:] = [np.sqrt(0.5), np.sqrt(0.5), 0, 0]
    for _ in range(3):
        assert not env.step(action)[2]
        assert env.reward() == 0
    trash[3:] = [1, 0, 0, 0]
    assert not env.step(action)[2]
    trash[3:] = [np.sqrt(0.5), np.sqrt(0.5), 0, 0]
    for _ in range(4):
        assert not env.step(action)[2]
    _, reward, done, _, _ = env.step(action)
    assert done and reward == pytest.approx(-1.0)
    assert env.reward() == 0


@pytest.mark.parametrize("angle, height", [(90, 0.051), (180, 0.043)])
def test_trash_overturned(angle, height):
    env = PickCubeEnv()
    env.reset(seed=4)
    move_gripper(env, opening=0.32, distance=0.03)
    mujoco.mj_forward(env.m, env.d)
    env.current_step += 1
    assert env.reward() > 0

    trash = env.d.joint("trash_joint").qpos
    trash[2] = height
    half = np.deg2rad(angle) / 2
    trash[3:] = [np.cos(half), np.sin(half), 0, 0]
    low, high = env.m.jnt_range[:6].T
    action = 2 * (env.d.ctrl - low) / (high - low) - 1
    for _ in range(4):
        assert not env.step(action)[2]
    previous = env.task_reward.total_reward
    _, reward, done, truncated, _ = env.step(action)
    assert done and not truncated and reward == pytest.approx(-1 - previous)
    assert env.task_reward.end_reason == "trash_tipped"
    assert env.task_reward.total_reward == pytest.approx(-1.0)
    assert env.reward() == 0


@pytest.mark.parametrize("seed, retry, height", [
    (0, False, 0.06), (21, False, 0.06), (57, False, 0.06), (0, True, 0.06), (1, True, 0.06),
    (0, False, 0.105), (0, False, 0.12), (3, False, 0.12),
])
def test_pick_cube_reward(seed, retry, height):
    env = PickCubeEnv()
    ref = PickCubeEnv()  # 单独求解关节角，测试环境只通过 step 运动。
    env.reset(seed=seed)
    ref.reset(seed=seed)
    low, high = env.m.jnt_range[:6].T
    total = env.task_reward.progress
    assert env.reward() == 0 and not env.is_terminal()

    def move(steps, smooth=False, instant=False):
        nonlocal total
        start = env.d.ctrl.copy()
        for i in range(steps):
            f = 1 if instant else min(1, (i + 1) / (steps * 0.75))
            if smooth:
                f = 0.5 - 0.5 * np.cos(np.pi * f)
            ctrl = start + f * (ref.d.ctrl - start)
            action = np.clip(2 * (ctrl - low) / (high - low) - 1, -1, 1)
            _, reward, done, truncated, _ = env.step(action)
            assert env.task_reward.progress in range(8)
            assert env.task_reward.abnormal_cost == 0
            total += reward
            assert total == env.task_reward.progress
            assert not truncated and env.reward() == 0
            if done:
                break

    cube = env.d.body(env.target_color).xpos
    move_gripper(ref, low[5], 0.03, target=cube)
    move(40, smooth=True)
    assert total == 2
    for attempt in range(1 + retry):
        if attempt:
            ref.d.ctrl[5] = 0.45
            move(30, instant=True)
            assert not env.is_terminal() and total < 3

        target = cube.copy()
        for opening, distance, steps in [(0.32, 0.03, 10), (0.32, -0.005, 10), (0.06, -0.005, 12),
                                         (0.04, -0.005, 8), (0.04, 0.07, 24)]:
            move_gripper(ref, opening, distance, target=target)
            move(steps)
        assert not env.is_terminal()
        assert 4 <= total <= 6
        assert env.task_reward.lifted

    target = env.d.body("trash").xpos + [0, 0, env.task_reward._rim_height + height]
    move_gripper(ref, 0.06, 0, target=target, pitch=1.2)
    move(50, smooth=True)
    assert total <= 6 and not env.is_terminal()
    ref.d.ctrl[5] = 0.6
    move(35, instant=True)
    assert env.task_reward.end_reason == "success"
    assert total == 7


def test_sparse_milestones_no_shaping(monkeypatch):
    visible = True
    monkeypatch.setattr(PickCubeReward, "_view", lambda self, points, ids: np.full(len(points), visible))
    monkeypatch.setattr(mujoco, "mj_step", lambda *args: None)
    env = PickCubeEnv(max_steps=8)
    env.reset(seed=4)
    task = env.task_reward
    assert task.progress == 1 and env.reward() == 0
    rewards = []
    for is_visible, distance in [(True, 0.08), (True, 0.06), (True, 0.02), (True, 0.02),
                              (True, 0.06), (False, 0.06), (True, 0.06), (False, 0.06)]:
        visible = is_visible
        move_gripper(env, 0.32, distance)
        mujoco.mj_forward(env.m, env.d)
        _, r, done, truncated, _ = env.step(np.zeros(6))
        rewards.append(r)
        assert env.reward() == 0
    assert rewards == [0, 0, 1, 0, -1, -1, 1, -1]
    assert truncated and not done and task.end_reason == "timeout"
    assert task.progress == task.abnormal_cost == 0


def test_sparse_failure_penalized_once():
    env = PickCubeEnv()
    env.reset(seed=4)
    env.d.joint(f"{env.target_color}_joint").qpos[:3] = [0.39, 0, 0.0099]
    _, reward, done, truncated, _ = env.step(np.zeros(6))
    assert done and not truncated and env.task_reward.end_reason == "cube_out_of_reach"
    assert reward == -1 and env.reward() == 0
    assert env.task_reward.abnormal_cost == 1


def test_sparse_carry_requires_current_lift_and_visible_bin(monkeypatch):
    env = PickCubeEnv()
    env.reset(seed=4)
    task = env.task_reward
    visible = False
    monkeypatch.setattr(task, "_view", lambda points, ids: np.full(len(points), visible))
    action = grasp_target(env)
    assert task.progress == 3
    for _ in range(7):
        env.step(action)
    assert task.lifted and task.progress == 4
    assert task._last_seen != env.current_step
    visible = True
    assert env.step(action)[1] == 1 and task.progress == 5
    assert task._last_seen == env.current_step
    joint = env.d.joint(f"{env.target_color}_joint")
    joint.qpos[:3] = env.d.body("trash").xpos + [0, 0, task._rim_height + 0.06]
    env.d.qvel[:] = 0
    mujoco.mj_forward(env.m, env.d)
    cube = env.d.geom(f"{env.target_color}_geom")
    task._placement(cube, task._grip_gap, cube.xpos)
    assert task._carry(cube, 0.06) == 6
    visible = False
    assert task._carry(cube, 0.06) == 4
    env.current_step += 1
    assert task._carry(cube, 0) == 3 and task.lifted
