from itertools import combinations

import mujoco
import numpy as np
import pytest

from walkbaby.scene.pick_cube import workspace_mask
from walkbaby.tasks.pick_cube import PickCubeEnv
from walkbaby.tasks.pick_cube import PickCubeReward


@pytest.fixture(autouse=True)
def disable_renderer(monkeypatch):
    monkeypatch.setattr("mujoco.Renderer", lambda *args, **kwargs: None)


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
        assert workspace_mask()[x, y + 450].all()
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


def test_search_baseline_and_reacquisition(monkeypatch):
    env = PickCubeEnv(target_color="red")
    count, found = 10, False

    def view(self, grid, seen, points, geom_ids):
        seen[:count] = True
        return np.full(len(points), found)

    monkeypatch.setattr(PickCubeReward, "_view", view)
    env.reset(seed=4)
    baseline = 0.2 * (count / len(env.task_reward._cube_points))
    assert env.task_reward.total_reward == pytest.approx(baseline)
    assert env.reward() == 0
    found = True
    assert env.reward() > 0
    found = False
    assert env.reward() == 0
    count *= 2
    assert env.reward() == pytest.approx(baseline)
    found = True
    assert env.reward() == 0 and not env.is_terminal()


def test_find_cube_occlusion():
    env = PickCubeEnv(target_color="red")
    env.reset(seed=4)
    move_gripper(env, opening=env.m.joint("gripper").range[0], distance=0.03)
    mujoco.mj_forward(env.m, env.d)

    # 用桶底挡住相机，即使夹爪位置正确也不能获得成功奖励。
    trash = env.d.joint(env.m.body("trash").jntadr[0]).qpos
    trash[:3] = (env.d.cam("wrist_cam").xpos + env.d.body(env.target_color).xpos) / 2
    mujoco.mj_forward(env.m, env.d)
    env.reward()
    assert env.task_reward._best_alignment == 0.0
    assert not env.is_terminal()


def test_pick_cube_out_of_reach():
    env = PickCubeEnv(target_color="red")
    for x, y in [(0.39, 0), (0.3, 0.25), (0.3, -0.25), (-0.1, 0), (0.2, -0.5)]:
        env.reset(seed=4)
        other = next(name for name in env.cubes if name != env.target_color)
        env.d.joint(f"{other}_joint").qpos[:2] = [0.4, 0]
        target = env.d.joint("red_cube_joint").qpos
        target[:2] = [0.21, 0.04]
        mujoco.mj_forward(env.m, env.d)
        assert env.reward() >= 0 and not env.is_terminal()

        previous = env.task_reward.total_reward
        target[:2] = [x, y]
        _, reward, terminated, truncated, _ = env.step(np.zeros(6))
        assert terminated and not truncated
        assert reward == -10.0 and env.task_reward.total_reward == previous + reward
        assert env.reward() == 0
    env.reset(seed=4)
    assert env.task_reward.total_reward == 0 and not env.is_terminal()


def test_workspace_mask():
    mask = workspace_mask()
    assert mask.shape == (451, 901) and mask.dtype == np.bool_
    assert not mask.flags.writeable
    env = PickCubeEnv(target_color="red")
    env.reset(seed=4)
    x, y = np.rint(env.task_reward._cube_points[:, :2] * 1000).astype(int).T
    assert mask[x, y + 450].all()

    # 原扇形边界之外的可达点不应受到惩罚。
    target = env.d.joint("red_cube_joint").qpos
    edge = np.flatnonzero(mask[:, 450])[-1]
    for x, y in [(305, 0), (165, 180), (165, -180), (350, 0), (edge + 2, 0)]:
        target[:2] = x / 1000, y / 1000
        mujoco.mj_fwdPosition(env.m, env.d)
        assert env.reward() >= 0 and not env.is_terminal()
    target[0] = (edge + 3) / 1000
    mujoco.mj_fwdPosition(env.m, env.d)
    assert env.reward() == -10 and env.is_terminal()


def test_grasp_cube_wrong_color():
    env = PickCubeEnv(target_color="red")
    env.reset(seed=4)
    move_gripper(env, opening=0.06, distance=-0.007, clearance=0.06)
    # 保持红色目标不变，把另一个方块换到两指之间。
    other = next(name for name in env.cubes if name != env.target_color)
    red = env.d.joint("red_cube_joint").qpos
    wrong = env.d.joint(f"{other}_joint").qpos
    red[:], wrong[:] = wrong.copy(), red.copy()
    low, high = env.m.jnt_range[:6].T
    action = 2 * (env.d.ctrl - low) / (high - low) - 1
    for _ in range(5):
        env.step(action)
        assert env.d.body(other).xpos[2] > 0.06
        assert env.task_reward.total_reward < 2 and not env.is_terminal()


def test_place_cube_near_inner_wall():
    env = PickCubeEnv()
    env.reset(seed=4)
    trash = env.d.body("trash")
    cube = env.d.joint(f"{env.target_color}_joint").qpos
    # 方块外侧距桶中心 44 mm，已在桶沿下方，距内壁还有 1 mm。
    cube[:3] = trash.xpos + trash.xmat.reshape(3, 3) @ [0.034, 0, 0.014]
    cube[3:] = trash.xquat
    low, high = env.m.jnt_range[:6].T
    action = 2 * (env.d.ctrl - low) / (high - low) - 1
    for i in range(15):
        if env.step(action)[2]:
            assert i >= 4
            break
    assert env.is_terminal() and env.task_reward.total_reward == 10


def test_airborne_cube_outside_mask():
    env = PickCubeEnv(target_color="red")
    env.reset(seed=4)
    cube = env.d.joint("red_cube_joint").qpos
    cube[:] = [0.4, 0, 0.1, 1, 0, 0, 0]
    mujoco.mj_forward(env.m, env.d)
    assert env.reward() >= 0 and not env.is_terminal()
    cube[2] = 0.0099
    mujoco.mj_forward(env.m, env.d)
    assert env.reward() == -10 and env.is_terminal()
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
    assert done and reward == -2
    assert env.reward() == 0


@pytest.mark.parametrize("seed, retry", [(0, False), (21, False), (57, False), (0, True), (1, True)])
def test_pick_cube_reward(seed, retry):
    env = PickCubeEnv()
    ref = PickCubeEnv()  # 单独求解关节角，测试环境只通过 step 运动。
    env.reset(seed=seed)
    ref.reset(seed=seed)
    low, high = env.m.jnt_range[:6].T
    total = 0.0
    assert env.reward() == 0 and not env.is_terminal()

    def move(steps, smooth=False, instant=False, drop=False):
        nonlocal total
        start = env.d.ctrl.copy()
        for i in range(steps):
            f = 1 if instant else min(1, (i + 1) / (steps * 0.75))
            if smooth:
                f = 0.5 - 0.5 * np.cos(np.pi * f)
            ctrl = start + f * (ref.d.ctrl - start)
            action = np.clip(2 * (ctrl - low) / (high - low) - 1, -1, 1)
            _, reward, done, truncated, _ = env.step(action)
            assert drop or reward >= 0
            total += reward
            assert not truncated and env.reward() == 0
            assert total == pytest.approx(env.task_reward.total_reward)
            if done:
                break

    cube = env.d.body(env.target_color).xpos
    move_gripper(ref, low[5], 0.03, target=cube)
    move(40, smooth=True)
    assert 0 < total < 2
    for attempt in range(1 + retry):
        if attempt:
            ref.d.ctrl[5] = 0.45
            move(30, instant=True, drop=True)
            assert not env.is_terminal() and total < 2

        target = cube.copy()
        for opening, distance, steps in [(0.32, 0.03, 10), (0.32, -0.005, 10), (0.06, -0.005, 12),
                                         (0.04, -0.005, 8), (0.04, 0.07, 24)]:
            move_gripper(ref, opening, distance, target=target)
            move(steps)
        assert 4 <= total < 6 and not env.is_terminal()

    target = env.d.body("trash").xpos + [0, 0, env.task_reward._rim_height + 0.06]
    move_gripper(ref, 0.06, 0, target=target, pitch=1.2)
    move(50, smooth=True)
    assert not env.is_terminal()
    ref.d.ctrl[5] = 0.6
    move(35, instant=True)
    assert env.is_terminal() and total == pytest.approx(10)
