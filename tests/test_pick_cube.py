from itertools import combinations

import numpy as np

from walkbaby.tasks.pick_cube import GraspCubeTask, PickCubeEnv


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
        dx = xy[:, 0] - spec.body("shoulder").pos[0]
        assert np.all(np.abs(xy[:, 1]) <= dx)
        assert np.all(np.hypot(dx, xy[:, 1]) <= 0.252)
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
            direction = env.d.site("gripperframe").xmat.reshape(3, 3)[:, 0]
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
