"""按指定颜色寻找、抓取、搬运和投放立方体。"""

from typing import Any
import gymnasium as gym
import numpy as np
import mujoco
import re

from walkbaby.scene import *
from walkbaby.scene.pick_cube import *
from walkbaby.tasks import Task


class PickCubeEnv(gym.Env):
    """The PickCube environment."""

    m: mujoco.MjModel
    d: mujoco.MjData

    def __init__(self, height=480, width=640):
        self.rng = np.random.Generator(np.random.get_bit_generator())
        self.height = height
        self.width = width
        self.cubes = []

        self.spec: mujoco.MjSpec = mujoco.MjSpec.from_file(str(SCENE_XML), {})
        self.action_space = gym.spaces.Box(-1, 1, (6,))

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed, options=options)

        # 1. 构建环境
        spec = self.spec.copy()

        # 1.1 场景随机化
        self.cubes = []
        if seed is not None:
            self.rng = np.random.default_rng(seed)

            # 1.2 随机地板的样式
            ground_style = self.rng.choice(ground.GROUND_STYLES)
            spec.geom(ground.GROUND_GEOM).material = ground_style

            # 1.3 随机立方体个数：1~4
            n_cube = self.rng.choice([1, 2, 3, 4])

            # 1.4 随机立方体的颜色
            cube_colors = self.rng.choice(list(CUBE_COLORS.keys()), n_cube, False)

            # 1.5 删除默认立方体
            spec.delete(spec.body("cube"))

            # 1.6 添加立方体
            cube_class = spec.find_default("task_cube")
            for i, color in enumerate(cube_colors):
                cube: mujoco.MjsBody = spec.worldbody.add_body(name=f"{color}_cube")
                cube.add_freejoint(name=f"{color}_cube_joint")
                cube.add_geom(
                    cube_class,
                    name=f"{color}_cube_geom",
                    rgba=CUBE_COLORS[color],
                )
                self.cubes.append(f"{color}_cube")

            # 1.7 调整 立方体 和 垃圾桶 的位置，保证不重叠且存在一定的间隙
            spec = self._layout(spec)
        else:
            self.cubes = ["cube"]

        # 1.2 编译场景
        self.m = spec.compile(None)
        self.d = mujoco.MjData(self.m)
        mujoco.mj_forward(self.m, self.d)

        # 2. 返回观测
        return self._observe(), {}

    def step(self, action):
        pass

    def render(self) -> np.ndarray:
        with mujoco.Renderer(self.m, height=self.height, width=self.width) as r:
            r.update_scene(self.d, camera=so101.CAMERA_WRIST_ID)
            return r.render()

    def _observe(self):
        # 1. 获取腕部相机的画面
        obs = {"pixels": {so101.CAMERA_WRIST: self.render()}, "joints": {}, "cubes": {}}

        # 2. 获取机器人的关节信息
        for name in so101.JOINT_ALL:
            j = self.d.joint(name)
            obs["joints"][name] = {"qpos": j.qpos, "qvel": j.qvel}

        # 3. 获取机器人的世界坐标
        base = self.d.body(so101.BODY_BASE)
        obs["base"] = {"xpos": base.xpos, "xquat": base.xquat}

        # 4. 获取立方体的位置
        for name in self.cubes:
            cube = self.d.body(name)
            obs["cubes"][name] = {"xpos": cube.xpos, "xquat": cube.xquat}

        # 5. 获取垃圾桶的位置
        b = self.d.body(trash.TRASH_BODY)
        obs["trash"] = {"xpos": b.xpos, "xquat": b.xquat}

        return obs

    def _layout(self, spec: mujoco.MjSpec):
        """把立方体和垃圾桶摆到工作台上。

        机械臂够得着的地方是基座前方的一个扇形：伸直了能到 far，
        但基座只转得过 arc 那么多角度。它静止时占着的那块地面不能放东西。

        摆放只吃 self.rng，同一个种子给出同一张桌子。
        """
        far = 0.44  # 伸直了够得着的距离，单位米，从基座算起。
        arc = 100  # 基座能转过的角度，度，前后各这么多。
        slack = 0.015  # 夹爪偏出多远还夹得住，单位米。
        shadow = ((-0.057, 0.399), (-0.056, 0.082))  # 机械臂静止时占着的那块地面。
        gap = 0.02  # 两个立方体之间的净间隙，单位米。
        yaw_range = (0.0, 2 * np.pi)  # 垃圾桶和立方体都随机转。
        attempts = 100  # 摆放不成，重排多少次。
        rng = self.rng
        n = len(self.cubes)
        shadow_mid = (
            (shadow[0][0] + shadow[0][1]) / 2,
            (shadow[1][0] + shadow[1][1]) / 2,
        )
        shadow_half = (
            (shadow[0][1] - shadow[0][0]) / 2,
            (shadow[1][1] - shadow[1][0]) / 2,
        )

        def reachable(xy):
            """机械臂够得着这个点吗。"""
            radius = np.linalg.norm(xy)
            angle = abs(np.degrees(np.arctan2(xy[1], xy[0])))
            return radius <= far + slack and angle <= arc

        def overlaps(a, a_half, b, b_half):
            """两个方框压在一起了吗。"""
            return (
                abs(a[0] - b[0]) < a_half[0] + b_half[0]
                and abs(
                    a[1] - b[1],
                )
                < a_half[1] + b_half[1]
            )

        def sample():
            """在够得着的地面上随机撒一个点。"""
            for _ in range(100):
                xy = rng.uniform(-far, far, 2)
                if reachable(xy):
                    return xy
            return np.array([far, 0.0])

        # 脚印：一个立方体和一只垃圾桶各占多大地方。
        cube_half = float(spec.body(self.cubes[0]).geoms[0].size[0])
        bin_half = float(
            np.max(
                [np.abs(g.pos[:2]) + g.size[:2] for g in spec.body(trash.TRASH_BODY).geoms],
            ),
        )
        separation = 2 * cube_half * np.sqrt(2) + gap  # 两个立方体的中心至少隔这么远
        best, best_gap = None, -np.inf

        for _ in range(attempts):
            # 1. 垃圾桶：随机一块空地，随机一个转角。脚印不能压着机械臂。
            bin_yaw = float(rng.uniform(*yaw_range))
            bin_span = bin_half * (abs(np.cos(bin_yaw)) + abs(np.sin(bin_yaw)))
            for _ in range(100):
                bin_xy = sample()
                if not overlaps(bin_xy, (bin_span, bin_span), shadow_mid, shadow_half):
                    break

            # 2. 立方体：一次撒一批位置，随机转角。脚印压不到机械臂和垃圾桶。
            yaws = rng.uniform(*yaw_range, n)
            span = cube_half * (np.abs(np.cos(yaws)) + np.abs(np.sin(yaws)))
            for _ in range(100):
                positions = np.array([sample() for _ in range(n)])
                clear = not any(overlaps(p, (s, s), shadow_mid, shadow_half) for p, s in zip(positions, span, strict=True))
                clear = clear and not any(overlaps(p, (s, s), bin_xy, (bin_span, bin_span)) for p, s in zip(positions, span, strict=True))
                if clear:
                    break

            # 3. 立方体之间留出间隙，夹爪才有地方下手。不够就重排。
            distance = np.linalg.norm(positions[:, None] - positions[None, :], axis=-1)
            distance[np.diag_indices(n)] = np.inf
            if distance.min() > best_gap:
                best, best_gap = positions, distance.min()
            if distance.min() >= separation:
                break
        positions = best  # 排了这么多遍，用离得最远的那一遍

        # 4. 写进场景。垃圾桶和立方体都站在地面上，转角是刚抽的。
        bin_body = spec.body(trash.TRASH_BODY)
        bin_body.pos = [bin_xy[0], bin_xy[1], 0.0]
        bin_body.quat = [np.cos(bin_yaw / 2), 0, 0, np.sin(bin_yaw / 2)]

        for name, (x, y), yaw in zip(self.cubes, positions, yaws, strict=True):
            body = spec.body(name)
            body.pos = [x, y, cube_half]
            body.quat = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]

        return spec


# gym.register(id="gym_walkbaby/pick_cube", entry_point=PickCubeEnv)
