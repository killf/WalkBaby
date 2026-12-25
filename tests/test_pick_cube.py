from itertools import combinations

import mujoco
import numpy as np
import pytest

from walkbaby.scene.pick_cube import workspace_mask
from walkbaby.tasks.pick_cube import FindCubeTask, FindTrashTask, GraspCubeTask, PickCubeEnv, PlaceCubeTask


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


def test_grasp_cube_initialize(monkeypatch):
    # 只验证运动学，测试环境无需 OpenGL。
    monkeypatch.setattr("mujoco.Renderer", lambda *args, **kwargs: None)
    for color in ("red", None):
        env = GraspCubeTask(target_color=color)
        for seed in (1, 4, 11):
            env.reset(seed=seed)
            if color:
                assert env.target_color == "red_cube"
            target = env.d.body(env.target_color).xpos
            fixed = env.d.geom("fixed_jaw_sph_tip1").xpos
            moving = env.d.geom("moving_jaw_sph_tip1").xpos
            offset = target - (fixed + moving) / 2
            direction = env.d.site("gripper_frame").xmat.reshape(3, 3)[:, 0]
            np.testing.assert_allclose(offset, 0.03 * direction, atol=1e-5)
            low, high = env.m.jnt_range[:6].T
            assert np.all((low <= env.d.ctrl) & (env.d.ctrl <= high))
            np.testing.assert_allclose(env.d.ctrl, env.d.qpos[:6])
            assert env.d.joint("gripper").qpos[0] == env.m.joint("gripper").range[0]

            camera = env.d.cam("wrist_cam")
            x, y, z = (target - camera.xpos) @ camera.xmat.reshape(3, 3)
            half_height = -z * np.tan(np.deg2rad(env.m.cam_fovy[0] / 2))
            assert abs(y) < half_height
            assert abs(x) < half_height * env.width / env.height


def test_find_trash_initialize(monkeypatch):
    monkeypatch.setattr("mujoco.Renderer", lambda *args, **kwargs: None)
    env = FindTrashTask()
    for seed in (1, 4, 42):
        env.reset(seed=seed)
        m, d = env.m, env.d
        cube = d.geom(f"{env.target_color}_geom")

        def clearance():
            return cube.xpos[2] - np.abs(cube.xmat[6:]) @ m.geom(cube.id).size

        np.testing.assert_allclose(clearance(), 0.06, atol=1e-6)
        assert d.time == 0
        mujoco.mj_step(m, d, round(1 / m.opt.timestep))
        assert clearance() > 0.055

        # 张开夹爪后，立方体应能自由落地
        d.ctrl[5] = 0.6
        mujoco.mj_step(m, d, round(0.4 / m.opt.timestep))
        assert abs(clearance()) < 0.001


def test_place_cube_initialize(monkeypatch):
    monkeypatch.setattr("mujoco.Renderer", lambda *args, **kwargs: None)
    env = PlaceCubeTask()
    for seed in (1, 4, 42):
        env.reset(seed=seed)
        m, d = env.m, env.d
        trash = d.body("trash")
        cube = d.body(env.target_color)
        fixed = d.geom("fixed_jaw_sph_tip1").xpos
        moving = d.geom("moving_jaw_sph_tip1").xpos
        np.testing.assert_allclose((fixed + moving) / 2, trash.xpos + [0, 0, 0.103], atol=1e-5)
        assert d.time == 0

        # 保持夹持一秒，再松开，立方体应落在桶底
        mujoco.mj_step(m, d, round(1 / m.opt.timestep))
        assert cube.xpos[2] > 0.10
        d.ctrl[5] = 0.6
        mujoco.mj_step(m, d, round(0.5 / m.opt.timestep))
        offset = (cube.xpos - trash.xpos) @ trash.xmat.reshape(3, 3)
        assert np.max(np.abs(offset[:2])) < 0.035
        np.testing.assert_allclose(offset[2], 0.014, atol=0.001)


def test_find_cube_reward_and_termination(monkeypatch):
    monkeypatch.setattr("mujoco.Renderer", lambda *args, **kwargs: None)
    env = FindCubeTask(target_color="red")
    env.reset(seed=4)
    assert env.reward() == 0.0
    assert not env.is_terminal()

    # 固定每步的最终姿态，排除控制器抖动造成的视野变化。
    monkeypatch.setattr("mujoco.mj_step", lambda m, d, n: mujoco.mj_forward(m, d))

    def scan(distance, yaw=0):
        env._move_gripper(env.spec, opening=env.m.joint("gripper").range[0], distance=distance)
        env.d.qpos[0] += yaw
        _, reward, terminated, _, info = env.step(np.zeros(6))
        assert env.reward() == 0.0
        assert info == {}
        assert terminated == (distance == 0.03 and yaw == 0)
        return reward

    first = scan(0.03, -0.4)
    assert 0 < first <= 0.2
    assert scan(0.03, -0.4) == 0
    wider = scan(0.03, 0.4)
    assert wider > 0
    assert env._total_reward == 0.2 * env._seen.mean()
    assert scan(0.03, -0.4) == 0
    assert env._state == 0

    far = scan(0.14)
    assert env._state == 1
    middle = scan(0.08)
    close = scan(0.07)
    assert min(far, middle, close) > 0
    assert scan(0.08) == 0
    assert scan(0.07) == 0
    finish = scan(0.03)
    assert finish > 0
    np.testing.assert_allclose(first + wider + far + middle + close + finish, 2.0)

    env.reset(seed=4)
    assert env._state == 0
    assert env._total_reward == 0
    assert scan(0.03, -0.4) == first

    # 目标中心移出画面，仍能看到立方体的一部分。
    assert scan(0.08, -0.4) > 0
    assert env._state == 1


def test_find_cube_occlusion(monkeypatch):
    monkeypatch.setattr("mujoco.Renderer", lambda *args, **kwargs: None)
    env = FindCubeTask(target_color="red")
    env.reset(seed=4)
    env._move_gripper(env.spec, opening=env.m.joint("gripper").range[0], distance=0.03)
    mujoco.mj_forward(env.m, env.d)

    # 用桶底挡住相机，即使夹爪位置正确也不能获得成功奖励。
    trash = env.d.joint(env.m.body("trash").jntadr[0]).qpos
    trash[:3] = (env.d.cam("wrist_cam").xpos + env.d.body(env.target_color).xpos) / 2
    mujoco.mj_forward(env.m, env.d)
    assert env._target_distance() <= env._tolerance
    assert env.reward() == 0.0
    assert not env.is_terminal()


def test_find_cube_initial_reward(monkeypatch):
    monkeypatch.setattr("mujoco.Renderer", lambda *args, **kwargs: None)
    monkeypatch.setattr("mujoco.mj_step", lambda m, d, n: mujoco.mj_forward(m, d))
    env = FindCubeTask(target_color="red")
    env.reset(seed=4)
    visible = np.arange(len(env._grid)) < len(env._grid) // 2
    baseline = 0.2 * visible.mean()
    monkeypatch.setattr(env, "_view", lambda: (visible.copy(), False))
    env.reset(seed=4)
    assert env._total_reward == baseline
    assert env.step(np.zeros(6))[1] == 0
    visible[:] = True
    assert env.step(np.zeros(6))[1] == 0.2 - baseline

    monkeypatch.setattr(env, "_view", lambda: (visible.copy(), True))
    env.reset(seed=4)
    assert env._total_reward > 0.2
    assert env.step(np.zeros(6))[1] == 0

def test_find_cube_tracking(monkeypatch):
    monkeypatch.setattr("mujoco.Renderer", lambda *args, **kwargs: None)
    env = FindCubeTask(target_color="red")
    env.reset(seed=4)
    env._move_gripper(env.spec, opening=0, distance=0.08)
    mujoco.mj_forward(env.m, env.d)
    assert env.reward() > 0
    previous = env._total_reward

    env._move_gripper(env.spec, opening=env.m.joint("gripper").range[0], distance=0.03)
    mujoco.mj_forward(env.m, env.d)
    trash = env.d.joint(env.m.body("trash").jntadr[0]).qpos
    original = trash.copy()
    trash[:3] = (env.d.cam("wrist_cam").xpos + env.d.body(env.target_color).xpos) / 2
    mujoco.mj_forward(env.m, env.d)
    assert env.reward() == 0
    assert env._state == 2 and not env.is_terminal()
    assert env._total_reward == previous

    trash[:] = original
    mujoco.mj_forward(env.m, env.d)
    assert env.reward() == 2.0 - previous
    assert env._state == 1 and env.is_terminal()


def test_find_cube_grasp_pose(monkeypatch):
    monkeypatch.setattr("mujoco.Renderer", lambda *args, **kwargs: None)
    env = FindCubeTask(target_color="red")
    env.reset(seed=4)
    closed = env.m.joint("gripper").range[0]
    # 指尖虽在位置容差内，但沿夹爪方向前进会偏离目标。
    target = env.d.body(env.target_color).xpos + [0.008, 0, 0.03]
    env._move_gripper(env.spec, opening=closed, distance=0, target=target)
    mujoco.mj_forward(env.m, env.d)
    env.reward()
    assert env._state == 1 and env._target_distance() <= env._tolerance
    assert not env.is_terminal() and env._total_reward < 2.0

    for opening, pitch, roll in [(0, 1.4, 0), (closed, 1.24, 0), (closed, 1.4, 0.3)]:
        env._move_gripper(env.spec, opening=opening, distance=0.03, pitch=pitch)
        env.d.qpos[4] = roll
        mujoco.mj_forward(env.m, env.d)
        env.reward()
        assert env._state == 1 and env._target_distance() <= env._tolerance
        assert not env.is_terminal() and env._total_reward < 2.0


def test_find_cube_step_updates_positions(monkeypatch):
    monkeypatch.setattr("mujoco.Renderer", lambda *args, **kwargs: None)
    env = FindCubeTask()
    for seed in range(5):
        env.reset(seed=seed)
        env.step(np.zeros(6))
        camera = env.d.cam("wrist_cam").xpos.copy()
        distance = env._target_distance()
        mujoco.mj_fwdPosition(env.m, env.d)
        np.testing.assert_allclose(camera, env.d.cam("wrist_cam").xpos)
        np.testing.assert_allclose(distance, env._target_distance())


def test_find_cube_search_again(monkeypatch):
    monkeypatch.setattr("mujoco.Renderer", lambda *args, **kwargs: None)
    env = FindCubeTask(target_color="red")
    visible = np.zeros(len(env._grid), dtype=bool)
    found = False
    monkeypatch.setattr(env, "_view", lambda: (visible.copy(), found))
    env.reset(seed=4)
    visible[:10] = True
    search = env.reward()
    found = True
    discovery = env.reward()
    assert search > 0 and discovery > 0

    found = False
    assert env.reward() == 0 and env._state == 2
    visible[10:20] = True
    np.testing.assert_allclose(env.reward(), search)
    assert env.reward() == 0
    found = True
    assert env.reward() == 0 and env._state == 1
    env._move_gripper(env.spec, opening=0, distance=0.08)
    mujoco.mj_forward(env.m, env.d)
    assert env.reward() > 0
    found = False
    assert env.reward() == 0 and not env.is_terminal()


def test_find_cube_out_of_reach(monkeypatch):
    monkeypatch.setattr("mujoco.Renderer", lambda *args, **kwargs: None)
    env = FindCubeTask(target_color="red")
    for x, y in [(0.39, 0), (0.3, 0.25), (0.3, -0.25), (-0.1, 0), (0.2, -0.5)]:
        env.reset(seed=4)
        other = next(name for name in env.cubes if name != env.target_color)
        env.d.joint(f"{other}_joint").qpos[:2] = [0.4, 0]
        target = env.d.joint("red_cube_joint").qpos
        target[:2] = [0.21, 0.04]
        mujoco.mj_forward(env.m, env.d)
        assert env.reward() >= 0 and not env.is_terminal()

        previous = env._total_reward
        target[:2] = [x, y]
        _, reward, terminated, truncated, _ = env.step(np.zeros(6))
        assert terminated and not truncated
        assert reward == -10.0 and env._total_reward == previous + reward
        assert env.reward() == 0


def test_workspace_mask(monkeypatch):
    monkeypatch.setattr("mujoco.Renderer", lambda *args, **kwargs: None)
    mask = workspace_mask()
    assert mask.shape == (451, 901) and mask.dtype == np.bool_
    assert not mask.flags.writeable
    env = FindCubeTask(target_color="red")
    env.reset(seed=4)
    x, y = np.rint(env._grid[:, :2] * 1000).astype(int).T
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


def test_distant_cube_pose(monkeypatch):
    monkeypatch.setattr("mujoco.Renderer", lambda *args, **kwargs: None)
    env = FindCubeTask(target_color="red")
    env.reset(seed=4)
    low, high = env.m.jnt_range[:6].T
    for y in [-0.18, 0.18]:
        target = env.d.joint("red_cube_joint").qpos
        target[:3] = [0.305, y, 0.01]
        env._move_gripper(env.spec, opening=env.m.joint("gripper").range[0], distance=0.03)
        mujoco.mj_forward(env.m, env.d)
        assert np.all((low <= env.d.ctrl) & (env.d.ctrl <= high))
        env.reward()
        assert env._state == 1 and env.is_terminal()

        env._move_gripper(env.spec, opening=0.06, distance=-0.007, clearance=0.06)
        mujoco.mj_forward(env.m, env.d)
        assert np.all((low <= env.d.ctrl) & (env.d.ctrl <= high))
        cube = env.d.geom("red_cube_geom")
        bottom = cube.xpos[2] - np.abs(cube.xmat[6:]) @ env.m.geom(cube.id).size
        np.testing.assert_allclose(bottom, 0.06, atol=1e-6)


def test_grasp_cube_reward(monkeypatch):
    """用控制信号完成一次抓取，检查每个阶段的增量。"""
    monkeypatch.setattr("mujoco.Renderer", lambda *args, **kwargs: None)
    env = GraspCubeTask(target_color="red")
    ref = GraspCubeTask(target_color="red")
    env.reset(seed=4)
    ref.reset(seed=4)
    assert env.reward() == 0 and not env.is_terminal()
    target = env.d.body(env.target_color).xpos.copy()
    low, high = env.m.jnt_range[:6].T
    total = 0.0

    def move(opening, distance, steps):
        nonlocal total
        ref._move_gripper(ref.spec, opening, distance, target=target)
        start = env.d.ctrl.copy()
        for i in range(steps):
            fraction = min(1, (i + 1) / (steps * 0.75))
            ctrl = start + fraction * (ref.d.ctrl - start)
            action = np.clip(2 * (ctrl - low) / (high - low) - 1, -1, 1)
            _, reward, done, truncated, _ = env.step(action)
            assert reward >= 0 and not truncated
            assert env.reward() == 0
            total += reward
            if done:
                break
        return total

    opened = move(0.32, 0.03, 10)
    aligned = move(0.32, -0.005, 10)
    assert 0 < opened < aligned <= 0.5
    assert 0.8 <= move(0.06, -0.005, 12) < 1.0
    move(0.04, -0.005, 8)
    assert not env.is_terminal()
    np.testing.assert_allclose(move(0.04, 0.07, 24), 2.0)
    assert env.is_terminal()


def test_grasp_cube_requires_continuous_contact(monkeypatch):
    monkeypatch.setattr("mujoco.Renderer", lambda *args, **kwargs: None)
    env = GraspCubeTask(target_color="red")
    env.reset(seed=4)
    env._move_gripper(env.spec, opening=0.06, distance=-0.007, clearance=0.06)
    mujoco.mj_forward(env.m, env.d)
    assert env.reward() == 1.5
    assert not env.is_terminal()

    # 张开活动指，方块仍在高处且接触固定指，必须中断保持计时。
    env.d.qpos[5] = 0.2
    mujoco.mj_forward(env.m, env.d)
    assert env.reward() == 0 and not env.is_terminal()
    env.d.qpos[5] = 0.06
    low, high = env.m.jnt_range[:6].T
    action = 2 * (env.d.ctrl - low) / (high - low) - 1
    for expected in (False, False, False, False, True):
        _, reward, done, _, _ = env.step(action)
        assert done == expected
        assert reward == (0.5 if expected else 0.0)


def test_grasp_cube_wrong_color(monkeypatch):
    monkeypatch.setattr("mujoco.Renderer", lambda *args, **kwargs: None)
    env = GraspCubeTask(target_color="red")
    env.reset(seed=4)
    env._move_gripper(env.spec, opening=0.06, distance=-0.007, clearance=0.06)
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
        assert env._total_reward == 0.0 and not env.is_terminal()


def test_grasp_cube_slip(monkeypatch):
    monkeypatch.setattr("mujoco.Renderer", lambda *args, **kwargs: None)
    env = GraspCubeTask(target_color="red")
    env.reset(seed=4)
    env._move_gripper(env.spec, opening=0.06, distance=-0.007, clearance=0.06)
    mujoco.mj_forward(env.m, env.d)
    assert env.reward() == 1.5
    env.d.joint("red_cube_joint").qvel[2] = -0.03
    env.reward()
    assert env._hold_start is None and not env.is_terminal()


def test_grasp_cube_alignment(monkeypatch):
    monkeypatch.setattr("mujoco.Renderer", lambda *args, **kwargs: None)
    env = GraspCubeTask(target_color="red")
    env.reset(seed=4)
    env.d.qpos[5] = 1.0
    mujoco.mj_forward(env.m, env.d)
    assert env.reward() == 0
    env.d.qpos[5] = 0.32
    mujoco.mj_forward(env.m, env.d)
    assert 0 < env.reward() < 0.1
    env._move_gripper(env.spec, opening=0.32, distance=-0.007)
    mujoco.mj_forward(env.m, env.d)
    assert env._score() > 0.45
    # 横向偏离夹爪中心后，即使插入深度合适也应降分。
    frame = env.d.site("gripper_frame").xmat.reshape(3, 3)
    env.d.joint("red_cube_joint").qpos[:3] += 0.02 * frame[:, 1]
    mujoco.mj_forward(env.m, env.d)
    assert env._score() < 0.11


def test_grasp_cube_out_of_reach(monkeypatch):
    monkeypatch.setattr("mujoco.Renderer", lambda *args, **kwargs: None)
    env = GraspCubeTask(target_color="red")
    env.reset(seed=4)
    env.d.joint("red_cube_joint").qpos[:2] = [0.4, 0]
    _, reward, done, truncated, _ = env.step(np.zeros(6))
    assert done and not truncated and reward == -10
    assert env.reward() == 0
    env.reset(seed=4)
    assert not env.is_terminal() and env.reward() == 0


def test_find_trash_reward(monkeypatch):
    monkeypatch.setattr("mujoco.Renderer", lambda *args, **kwargs: None)
    env = FindTrashTask()
    ref = PlaceCubeTask()
    env.reset(seed=0)
    ref.reset(seed=0)
    assert env.reward() == 0 and not env.is_terminal()
    initial = env._total_reward
    start = env.d.ctrl.copy()
    low, high = env.m.jnt_range[:6].T
    total = 0.0
    for i in range(55):
        progress = 0.5 - 0.5 * np.cos(np.pi * min(1, (i + 1) / 40))
        ctrl = start + progress * (ref.d.ctrl - start)
        _, reward, done, _, _ = env.step(2 * (ctrl - low) / (high - low) - 1)
        assert reward >= 0 and env.reward() == 0
        total += reward
        if done:
            break
    assert done and env._state == 1
    np.testing.assert_allclose(initial + total, 2.0)


def test_find_trash_reacquire_and_drop(monkeypatch):
    monkeypatch.setattr("mujoco.Renderer", lambda *args, **kwargs: None)
    env = FindTrashTask()
    env.reset(seed=0)
    visible = env._seen.copy()
    found = True
    monkeypatch.setattr(env, "_view", lambda: (visible.copy(), found))
    assert env.reward() > 0
    found = False
    visible[:] = True
    assert env.reward() > 0 and env._state == 2
    found = True
    assert env.reward() == 0 and env._state == 1
    env.d.qpos[5] = 0.6
    mujoco.mj_forward(env.m, env.d)
    assert env.reward() == -2.0 and env.is_terminal()
    assert env.reward() == 0
    env.reset(seed=0)
    assert not env.is_terminal()
    env.d.joint(f"{env.target_color}_joint").qpos[:2] = (0.4, 0)
    mujoco.mj_forward(env.m, env.d)
    assert env.reward() == -10.0 and env.is_terminal()


def test_place_cube_reward(monkeypatch):
    monkeypatch.setattr("mujoco.Renderer", lambda *args, **kwargs: None)
    env = PlaceCubeTask()
    for seed in (0, 4, 42):
        env.reset(seed=seed)
        assert not env.is_terminal() and env.reward() == 0
        low, high = env.m.jnt_range[:6].T
        ctrl = env.d.ctrl.copy()
        ctrl[5] = 0.6
        total = env._total_reward
        for i in range(30):
            _, reward, done, _, _ = env.step(2 * (ctrl - low) / (high - low) - 1)
            total += reward
            assert reward >= 0 and env.reward() == 0
            if i == 1:
                assert env._state == 1 and not done
            if done:
                break
        assert done and env._state == 2 and i >= env._settle_steps
        np.testing.assert_allclose(total, 2.0)


def test_place_cube_miss(monkeypatch):
    monkeypatch.setattr("mujoco.Renderer", lambda *args, **kwargs: None)
    env = PlaceCubeTask(target_color="red")
    env.reset(seed=4)
    # 其他方块落入桶内，指定方块落在桶外。
    other = next(name for name in env.cubes if name != env.target_color)
    env.d.joint(f"{other}_joint").qpos[:3] = env.d.body("trash").xpos + [0, 0, 0.014]
    env.d.joint("red_cube_joint").qpos[:3] = [0.17, -0.17, 0.0099]
    mujoco.mj_forward(env.m, env.d)
    assert env.reward() == -2 and env.is_terminal()
    assert env.reward() == 0

    env.reset(seed=4)
    env.d.joint("red_cube_joint").qpos[:3] = [0.4, 0, 0.0099]
    mujoco.mj_forward(env.m, env.d)
    assert env.reward() == -10 and env.is_terminal()
    assert env.reward() == 0


def test_place_cube_near_inner_wall(monkeypatch):
    monkeypatch.setattr("mujoco.Renderer", lambda *args, **kwargs: None)
    env = PlaceCubeTask()
    env.reset(seed=4)
    trash = env.d.body("trash")
    cube = env.d.joint(f"{env.target_color}_joint").qpos
    # 方块外侧距桶中心 44 mm，已在桶沿下方，距内壁还有 1 mm。
    cube[:3] = trash.xpos + trash.xmat.reshape(3, 3) @ [0.034, 0, 0.014]
    cube[3:] = trash.xquat
    low, high = env.m.jnt_range[:6].T
    action = 2 * (env.d.ctrl - low) / (high - low) - 1
    for _ in range(15):
        if env.step(action)[2]:
            break
    assert env._state == 2 and env._total_reward == 2


@pytest.mark.parametrize("task", [FindCubeTask, FindTrashTask])
def test_tracking_records_visible_grid_without_search_bonus(monkeypatch, task):
    monkeypatch.setattr("mujoco.Renderer", lambda *args, **kwargs: None)
    env = task()
    env.reset(seed=0)
    visible = env._seen.copy()
    unseen = np.flatnonzero(~visible)
    found = True
    monkeypatch.setattr(env, "_view", lambda: (visible.copy(), found))
    env.reward()
    visible[unseen[:10]] = True
    assert env.reward() == 0
    assert env._seen[unseen[:10]].all()
    found = False
    visible[unseen[10]] = True
    np.testing.assert_allclose(env.reward(), 0.2 / len(visible))
    assert env.reward() == 0


@pytest.mark.parametrize("task", [FindCubeTask, GraspCubeTask, PlaceCubeTask])
def test_airborne_cube_outside_mask(monkeypatch, task):
    monkeypatch.setattr("mujoco.Renderer", lambda *args, **kwargs: None)
    env = task(target_color="red")
    env.reset(seed=4)
    cube = env.d.joint("red_cube_joint").qpos
    cube[:] = [0.4, 0, 0.1, 1, 0, 0, 0]
    mujoco.mj_forward(env.m, env.d)
    assert env.reward() >= 0 and not env.is_terminal()
    cube[2] = 0.0099
    mujoco.mj_forward(env.m, env.d)
    assert env.reward() == -10 and env.is_terminal()
    assert env.reward() == 0


def test_carry_outside_table_and_back(monkeypatch):
    monkeypatch.setattr("mujoco.Renderer", lambda *args, **kwargs: None)
    env = FindTrashTask()
    env.reset(seed=0)
    low, high = env.m.jnt_range[:6].T
    start = env.d.ctrl.copy()
    for i in [*range(1, 19), *range(17, -1, -1)]:
        ctrl = start.copy()
        ctrl[3] -= i * 0.025
        _, reward, done, _, _ = env.step(2 * (ctrl - low) / (high - low) - 1)
        assert not done and reward >= 0
        if i == 18:
            assert env._out_of_reach()
    assert not env._out_of_reach()


def test_place_cube_tilt(monkeypatch):
    monkeypatch.setattr("mujoco.Renderer", lambda *args, **kwargs: None)
    env = PlaceCubeTask()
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
