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

        self.spec: mujoco.MjSpec = mujoco.MjSpec.from_file(str(SCENE_XML), {})
        self.action_space = gym.spaces.Box(-1, 1, (6,))

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        # 1. 构建环境
        spec = self.spec.copy()

        # 1.1 场景随机化
        if seed is not None:
            # 1.2 随机立方体个数：1~4
            n_cube = self.rng.choice([1, 2, 3, 4])

            # 1.3 随机立方体的颜色
            cube_colors = self.rng.choice(list(CUBE_COLORS.keys()), n_cube)
            print(cube_colors)
            # spec.body("cube")

            # 1.4 随机地板的样式
            spec.geom(ground.GROUND_GEOM).material = self.rng.choice(
                ground.GROUND_STYLES,
            )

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
        obs = {"pixels": {so101.CAMERA_WRIST: self.render()}, "joints": {}}
        for name in so101.JOINT_ALL:
            j = self.d.joint(name)
            obs["joints"][name] = {"qpos": j.qpos, "qvel": j.qvel}

        base = self.d.body(so101.BODY_BASE)
        obs["base"] = {"xpos": base.xpos, "xquat": base.xquat}

        cube = self.d.body("cube")
        print(cube)

        return obs

# gym.register(id="gym_walkbaby/pick_cube", entry_point=PickCubeEnv)
