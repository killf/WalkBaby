"""按指定颜色寻找、抓取、搬运和投放立方体。"""
import gymnasium as gym
import numpy as np
import mujoco

from walkbaby.scene import *
from walkbaby.scene.pick_cube import *


class PickCubeEnv(gym.Env):
    """The PickCube environment."""

    m: mujoco.MjModel
    d: mujoco.MjData
    r: mujoco.Renderer

    def __init__(self, height=480, width=640):
        self.rng = np.random.Generator(np.random.get_bit_generator())
        self.height = height
        self.width = width
        self.cubes = []

        self.spec: mujoco.MjSpec = mujoco.MjSpec.from_file(str(SCENE_XML), {})
        self.action_space = gym.spaces.Box(-1, 1, (6,))
        self.observation_space = gym.spaces.Dict({
            "qpos": gym.spaces.Box(-1, 1, (6,)),
            "qvel": gym.spaces.Box(-1, 1, (6,)),
        })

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
                cube.add_geom(cube_class, name=f"{color}_cube_geom", rgba=CUBE_COLORS[color])
                self.cubes.append(f"{color}_cube")

            # 1.7 调整 立方体 和 垃圾桶 的位置，保证不重叠且存在一定的间隙
            spec = self._layout(spec)
        else:
            self.cubes = ["cube"]

        # 1.2 编译场景
        self.m = spec.compile(None)
        self.d = mujoco.MjData(self.m)
        self.r = mujoco.Renderer(self.m, height=self.height, width=self.width)
        mujoco.mj_forward(self.m, self.d)

        # 2. 返回观测
        return self._observe(), {}

    def step(self, action):
        """
            输入控制信号，并将时间向前推进。
            仿真环境的时间步为：self.m.opt.timestep=0.002，由于设备性能比较低，我们期望1s输出25个控制信号，1s推理一次，因此n_step=20。
            关节的可活动范围：self.m.jnt_range[:6]
            注意：action的范围是-1~1，需要投影到真正的范围
        """
        low, high = self.m.jnt_range[:6, 0], self.m.jnt_range[:6, 1]

        self.d.ctrl[:] = (action + 1) * (high - low) / 2 + low
        mujoco.mj_step(self.m, self.d, int(1 / self.m.opt.timestep / 25))
        return self._observe(), 0., False, False, {}

    def render(self) -> np.ndarray:
        """渲染并获取腕部相机所看到的画面，格式：rgb"""
        self.r.update_scene(self.d, camera=so101.CAMERA_WRIST_ID)
        return self.r.render()

    def _observe(self):
        """获取每个关节的广义坐标和广义速度"""
        return {"qpos": self.d.qpos[:6], "qvel": self.d.qvel[:6]}

    def _layout(self, spec: mujoco.MjSpec):
        """把立方体和垃圾桶摆到工作台上。 工作空间：x的范围0.15~0.32，y的范围-0.2~0.2"""
        # 1. 摆放垃圾桶
        trash_body = spec.body("trash")
        x = self.rng.uniform(0.15, 0.32)
        y = self.rng.uniform(-0.2, 0.2)
        trash_body.pos = (0.15, -0.1, 0)

        # 垃圾桶的占位
        sx, sy, _ = spec.geom("trash_floor").size
        x1, x2 = x - sx / 2 - 0.01, x + sx / 2 + 0.01
        y1, y2 = y - sy / 2 - 0.01, y + sy / 2 + 0.01

        # 2. 摆放立方体
        for cube in self.cubes:
            cube_body = spec.body(cube)
            print(cube_body)

        return spec

    def close(self):
        """关闭"""
        self.r.close()
        del self.m, self.d, self.r


gym.register(id="walkbaby/pick_cube", entry_point="walkbaby.tasks.pick_cube:PickCubeEnv")
