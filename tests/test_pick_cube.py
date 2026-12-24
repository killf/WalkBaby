from itertools import combinations

import numpy as np

from walkbaby.tasks.pick_cube import PickCubeEnv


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
