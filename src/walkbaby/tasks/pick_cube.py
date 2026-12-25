"""按指定颜色寻找、抓取、搬运和投放立方体。"""
import gymnasium as gym
import numpy as np
from numpy.typing import NDArray
import mujoco

from walkbaby.scene import *
from walkbaby.scene.pick_cube import *

__all__ = ["PickCubeEnv", "FindCubeTask", "GraspCubeTask", "FindTrashTask", "PlaceCubeTask"]


class PickCubeEnv(gym.Env):
    """The PickCube environment."""

    m: mujoco.MjModel
    d: mujoco.MjData
    r: mujoco.Renderer
    target_color: str
    _groups: NDArray[np.uint8] = mujoco.MjvOption().geomgroup.copy()
    _out_of_reach_penalty: float = -10.0

    def __init__(self, height=480, width=640, **kwargs):
        self.rng = np.random.Generator(np.random.get_bit_generator())
        self.height = height
        self.width = width
        self.cubes: list[str] = []
        self._fixed_color = (kwargs.get("target_color") or "").removesuffix("_cube")
        self.max_steps = kwargs.get("max_steps", 25 * 60)
        self.current_step = 0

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

        if self._fixed_color and self._fixed_color not in cube_colors:
            cube_colors[0] = self._fixed_color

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

        # 1.8 编译场景，初始化关节位置
        self.m = spec.compile(None)
        self.d = mujoco.MjData(self.m)
        self.target_color = f"{self._fixed_color}_cube" if self._fixed_color else self.rng.choice(self.cubes)
        self.initialize(spec=spec)
        self.r = mujoco.Renderer(self.m, height=self.height, width=self.width)
        mujoco.mj_forward(self.m, self.d)

        # 2. 返回观测
        self.current_step = 0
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
        mujoco.mj_fwdPosition(self.m, self.d)

        self.current_step += 1
        return self._observe(), self.reward(), self.is_terminal(), self.is_truncated(), {}

    def render(self) -> np.ndarray:
        """渲染并获取腕部相机所看到的画面，格式：rgb"""
        self.r.update_scene(self.d, camera=so101.CAMERA_WRIST_ID)
        return self.r.render()

    def _observe(self):
        """获取每个关节的广义坐标和广义速度"""
        return {"qpos": self.d.qpos[:6], "qvel": self.d.qvel[:6]}

    def _layout(self, spec: mujoco.MjSpec):
        """把立方体和垃圾桶摆到工作台上。工作空间：x的范围0.15~0.32，y的范围-0.2~0.2"""
        # 1. 按 5 毫米采样工作台，保留有抓取准备姿态的位置。
        x, y = np.mgrid[150:321:5, -200:201:5]
        mask = ~workspace_mask()[x, y + 450]
        x, y = x / 1000, y / 1000

        # 2. 先摆垃圾桶，再摆立方体。按半对角线预留旋转空间
        edge = np.minimum.reduce([x - 0.15, 0.32 - x, 0.2 - np.abs(y)])
        cube_r = 0.01 * np.sqrt(2)
        for name in ["trash", *self.cubes]:
            r = 0.051 * np.sqrt(2) if name == "trash" else cube_r
            i, j = self.rng.choice(np.argwhere(~mask & (edge >= r)))
            body = spec.body(name)
            body.pos = (x[i, j], y[i, j], 0 if name == "trash" else 0.01)
            angle = self.rng.uniform(0, 2 * np.pi)
            body.quat = (np.cos(angle / 2), 0, 0, np.sin(angle / 2))

            # 3. 标记下一个立方体不能放的位置，物体之间至少留 1 厘米
            mask[np.hypot(x - x[i, j], y - y[i, j]) < r + cube_r + 0.01] = True

        return spec

    def close(self):
        """关闭"""
        self.r.close()
        del self.m, self.d, self.r

    def initialize(self, *args, **kwargs) -> None:
        """初始化"""
        pass

    def reward(self) -> float:
        """计算奖励函数"""
        return 0.

    def is_terminal(self) -> bool:
        """是否终止"""
        return False

    def is_truncated(self) -> bool:
        """"""
        return self.current_step >= self.max_steps

    def _on_table(self) -> bool:
        """二维抓取掩码只适用于桌面附近的方块。"""
        cube = self.d.geom(f"{self.target_color}_geom")
        bottom = cube.xpos[2] - np.abs(cube.xmat[6:]) @ self.m.geom_size[cube.id]
        return bool(bottom <= 0.002)

    def _out_of_reach(self) -> bool:
        # 目标中心周围预留 2 毫米容差，避免边界抖动导致误罚。
        x, y = np.rint(self.d.body(self.target_color).xpos[:2] * 1000).astype(int)
        y += 450
        mask = workspace_mask()
        inside = 0 <= x < mask.shape[0] and 0 <= y < mask.shape[1]
        return not inside or not mask[max(0, x - 2):x + 3, max(0, y - 2):y + 3].any()

    def _visible_points(self, grid, points, geom_ids) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
        """腕部相机能看到的网格点和目标采样点。"""
        camera = self.d.cam(so101.CAMERA_WRIST_ID)
        rays = np.vstack((grid, points)) - camera.xpos

        # 只对视锥内的点检测遮挡。
        x, y, z = (rays @ camera.xmat.reshape(3, 3)).T
        h = -z * np.tan(np.deg2rad(self.m.cam_fovy[camera.id] / 2))
        visible = (np.abs(x) < h * self.width / self.height) & (np.abs(y) < h)
        indices = np.flatnonzero(visible)
        if indices.size:
            vectors = rays[indices]
            lengths = np.linalg.norm(vectors, axis=1)
            vectors /= lengths[:, None]
            hit = np.empty(indices.size, dtype=np.int32)
            depth = np.empty(indices.size)
            mujoco.mj_multiRay(
                self.m, self.d, camera.xpos, vectors.ravel(), self._groups, True,
                self.m.cam_bodyid[camera.id], hit, depth, None, indices.size, lengths.max(),
            )
            # 网格只需无遮挡，目标射线则必须命中对应的几何体。
            n = np.searchsorted(indices, len(grid))
            visible[indices[:n]] = (depth[:n] < 0) | (depth[:n] >= lengths[:n])
            expected = np.broadcast_to(geom_ids, len(points))
            visible[indices[n:]] = hit[n:] == expected[indices[n:] - len(grid)]

        return visible[:len(grid)], visible[len(grid):]

    def _grasped(self, cube, axis) -> bool:
        """两指必须分别接触目标中心的两侧，排除单指推碰和压在顶面。"""
        fixed = self.m.body("gripper").id
        moving = self.m.body("moving_jaw_so101_v1").id
        left = right = False
        for contact in self.d.contact:
            a, b = contact.geom
            if cube.id not in (a, b) or contact.dist > 0:
                continue
            body = self.m.geom_bodyid[b if a == cube.id else a]
            # 将接触法线统一为从夹爪指向方块，要求两侧相向施力。
            normal = contact.frame[:3] if b == cube.id else -contact.frame[:3]
            offset = (contact.pos - cube.xpos) @ axis
            left |= body == fixed and offset < -0.005 and normal @ axis > 0.5
            right |= body == moving and offset > 0.005 and normal @ axis < -0.5
        return bool(left and right)

    def _slip_speed(self, cube) -> float:
        """比较方块中心与夹爪在同一世界坐标处的速度，排除整体平移和旋转。"""
        jac = np.empty((3, self.m.nv))
        mujoco.mj_jac(self.m, self.d, jac, None, cube.xpos, self.m.body("gripper").id)
        velocity = self.d.joint(f"{self.target_color}_joint").qvel[:3]
        return float(np.linalg.norm(velocity - jac @ self.d.qvel))

    def _move_gripper(self, spec, opening, distance, clearance=0., target=None, pitch=None):
        # 1. 转向目标，设置夹爪俯角
        cube = self.d.joint(f"{self.target_color}_joint").qpos
        if target is None:
            target = cube[:3]
        x, y, _ = target - spec.body("shoulder").pos
        # 远端减小俯角，避免腕关节超限。
        if pitch is None:
            pitch = 1.4 if np.hypot(x, y) <= 0.28 else (1.15 if clearance else 1.251)
        q = self.d.qpos[:6]
        q[:] = (-np.arctan2(y, x), -0.4, 0.5, pitch - 0.1, 0, opening)

        # 2. 夹持时立方体随夹爪倾斜，用竖直方向的投影计算中心高度
        gripper = self.d.body("gripper")
        if clearance:
            mujoco.mj_fwdPosition(self.m, self.d)
            size = self.m.geom(f"{self.target_color}_geom").size
            target[2] = clearance + np.abs(gripper.xmat.reshape(3, 3)[2]) @ size

        # 3. 沿夹爪方向，以两指尖中点为基准求解关节角度
        fixed = self.d.geom("fixed_jaw_sph_tip1")
        moving = self.d.geom("moving_jaw_sph_tip1")
        frame = self.d.site("gripper_frame")
        jac = np.zeros((3, self.m.nv))
        for _ in range(8):
            mujoco.mj_fwdPosition(self.m, self.d)
            tip = (fixed.xpos + moving.xpos) / 2
            point = tip + distance * frame.xmat.reshape(3, 3)[:, 0]
            delta = target - point
            if np.linalg.norm(delta) < 1e-5:
                break

            # 肩、肘、腕的俯仰角之和保持不变
            mujoco.mj_jac(self.m, self.d, jac, None, point, gripper.id)
            jac[:, 1:3] -= jac[:, 3:4]
            q[:3] += np.linalg.solve(jac[:, :3], delta)
            q[3] = pitch - q[1] - q[2]

        if clearance:
            mujoco.mj_fwdPosition(self.m, self.d)
            cube[3:] = gripper.xquat
        self.d.ctrl[:] = q


class FindCubeTask(PickCubeEnv):
    """找到指定颜色的立方体，并将机械爪放到立方体的上方"""

    _tolerance: float = 0.01
    _grid: NDArray[np.float64] = np.mgrid[165:311:20, -180:181:20, 10:11].reshape(3, -1).T / 1000
    _corners: NDArray[np.float64] = np.mgrid[-1:2:2, -1:2:2, -1:2:2].reshape(3, -1).T * 0.95

    _seen: NDArray[np.bool_]
    _search_count: int
    _state: int  # 0 搜索，1 目标可见，2 重新搜索，3 目标越界
    _best_approach: float
    _total_reward: float

    def initialize(self, spec: mujoco.MjSpec, **kwargs):
        """以初始视野为探索起点。"""
        mujoco.mj_fwdPosition(self.m, self.d)
        x, y = np.rint(self._grid[:, :2] * 1000).astype(int).T
        self._grid = self._grid[workspace_mask()[x, y + 450]]
        self._best_approach = 0.0
        self._seen, found = self._view()
        self._search_count = int(self._seen.sum())
        self._state = 1 if found else 0
        self._total_reward = self._score()

    def _view(self) -> tuple[NDArray[np.bool_], bool]:
        """目标中心或至少两个顶点可见。"""
        cube = self.d.geom(f"{self.target_color}_geom")
        corners = (self._corners * self.m.geom_size[cube.id]) @ cube.xmat.reshape(3, 3).T
        points = np.vstack((cube.xpos, cube.xpos + corners))
        grid, target = self._visible_points(self._grid, points, cube.id)
        return grid, bool(target[0] or target[1:].sum() >= 2)

    def _tip_offset(self) -> NDArray[np.float64]:
        """从两指尖中点指向目标中心的向量。"""
        fixed = self.d.geom("fixed_jaw_sph_tip1").xpos
        moving = self.d.geom("moving_jaw_sph_tip1").xpos
        return self.d.body(self.target_color).xpos - (fixed + moving) / 2

    def _target_distance(self) -> float:
        return float(np.linalg.norm(self._tip_offset() + [0, 0, 0.03]))

    def _score(self) -> float:
        """探索覆盖率和最佳接近程度分别计分，重新搜索时保留接近进度。"""
        if self._state == 1:
            if self.is_terminal():
                return 2.0
            self._best_approach = max(self._best_approach, 0.8 / (1 + 10 * self._target_distance()))
        return 0.2 * (self._search_count / self._seen.size) + self._best_approach

    def reward(self) -> float:
        """只返回本步增量，目标越界时一次性扣分。"""
        if self._state == 3:
            return 0.0

        if self._on_table() and self._out_of_reach():
            self._state = 3
            self._total_reward += self._out_of_reach_penalty
            return self._out_of_reach_penalty

        visible, found = self._view()
        if found:
            self._state = 1
        else:
            self._search_count += int(np.count_nonzero(visible & ~self._seen))
            if self._state == 1:
                self._state = 2
        self._seen |= visible

        previous = self._total_reward
        self._total_reward = max(previous, self._score())
        return self._total_reward - previous

    def is_terminal(self) -> bool:
        """目标越界失败，或夹爪以抓取姿态到达目标上方。"""
        if self._state == 3:
            return True
        if self._state != 1 or self._target_distance() > self._tolerance:
            return False
        q = self.d.qpos
        closed = q[5] <= self.m.joint("gripper").range[0] + 0.05
        aligned = abs(q[1:4].sum() - 1.4) <= 0.15 and abs(q[4]) <= 0.15
        # 沿夹爪方向前进 3 厘米后，指尖中点应对准立方体。
        direction = self.d.site("gripper_frame").xmat.reshape(3, 3)[:, 0]
        aimed = np.linalg.norm(self._tip_offset() - 0.03 * direction) <= self._tolerance
        return bool(closed and aligned and aimed)


class GraspCubeTask(PickCubeEnv):
    """夹起指定颜色的立方体"""

    _total_reward: float
    _hold_start: int | None
    _lift_height: float = 0.06
    _hold_steps: int = 5
    _failed: bool

    def initialize(self, spec: mujoco.MjSpec, **kwargs):
        """保持夹爪闭合，从斜上方对准目标立方体。"""
        self._move_gripper(spec, opening=self.m.joint("gripper").range[0], distance=0.03)
        mujoco.mj_fwdPosition(self.m, self.d)
        self._hold_start = None
        self._failed = False
        self._total_reward = self._score()

    def _score(self) -> float:
        fixed = self.d.geom("fixed_jaw_sph_tip1").xpos
        moving = self.d.geom("moving_jaw_sph_tip1").xpos
        gap = np.linalg.norm(moving - fixed)
        cube = self.d.geom(f"{self.target_color}_geom")
        axis = (moving - fixed) / max(gap, 1e-6)

        if not self._grasped(cube, axis):
            self._hold_start = None
            if self._on_table() and self._out_of_reach():
                self._failed = True
                return self._out_of_reach_penalty
            if gap <= 0.005 or gap >= 0.065:
                return 0.0
            for name in self.cubes:
                if name != self.target_color and self._grasped(self.d.geom(f"{name}_geom"), axis):
                    return 0.0

            # 指尖间距 32～42 毫米可容纳旋转后的方块，过度张开则降分。
            opening = min(1.0, (gap - 0.005) / 0.027, (0.065 - gap) / 0.023)
            frame = self.d.site("gripper_frame").xmat.reshape(3, 3)
            depth, lateral, offset = (cube.xpos - (fixed + moving) / 2) @ frame
            if abs(offset) >= gap / 2:
                return 0.0
            # 与搬运初始姿态一致，目标中心位于指尖内侧 7 毫米。
            error = ((depth + 0.007) / 0.015) ** 2 + (lateral / 0.01) ** 2 + (offset / 0.01) ** 2
            return float(0.5 * opening / (1 + error))

        # 用最低点计算离地高度，允许夹持后沉降 2 毫米。
        height = cube.xpos[2] - np.abs(cube.xmat[6:]) @ self.m.geom_size[cube.id]
        if height < self._lift_height - 0.002 or self._slip_speed(cube) > 0.015:
            self._hold_start = None
        elif self._hold_start is None:
            self._hold_start = self.current_step

        if self.is_terminal():
            return 2.0
        return 0.8 + 0.7 * float(np.clip(height / self._lift_height, 0, 1))

    def reward(self) -> float:
        """按张开对准、夹住目标、抬升和稳定保持的进度返回增量。"""
        if self._failed:
            return 0.0
        previous = self._total_reward
        score = self._score()
        self._total_reward = previous + score if self._failed else max(previous, score)
        return self._total_reward - previous

    def is_terminal(self) -> bool:
        return self._failed or (self._hold_start is not None and self.current_step - self._hold_start + 1 >= self._hold_steps)


class FindTrashTask(PickCubeEnv):
    """夹住目标立方体，找到垃圾桶并移至桶口上方。"""

    _grid: NDArray[np.float64]
    _rim_ids: NDArray[np.int32]
    _rim_height: float
    _seen: NDArray[np.bool_]
    _search_count: int
    _state: int  # 0 搜索，1 桶沿可见，2 重新搜索，3 搬运失败
    _best_approach: float
    _total_reward: float
    _hold_start: int | None
    _hold_steps: int = 5
    _drop_penalty: float = -2.0

    def initialize(self, spec: mujoco.MjSpec, **kwargs):
        """夹住目标立方体，使其最低点离地 6 厘米。"""
        self._move_gripper(spec, opening=0.06, distance=-0.007, clearance=0.06)
        mujoco.mj_fwdPosition(self.m, self.d)
        self._rim_ids = np.array([self.m.geom(f"trash_wall_{side}_rim").id for side in ("px", "nx", "py", "ny")], dtype=np.int32)
        rim = spec.geom("trash_wall_px_rim")
        self._rim_height = rim.pos[2] + rim.size[2]

        # 按布局中垃圾桶中心的可选位置采样。
        x, y = np.mgrid[225:246:5, -125:126:5]
        valid = workspace_mask()[x, y + 450]
        self._grid = np.column_stack((x[valid] / 1000, y[valid] / 1000, np.full(valid.sum(), self._rim_height)))
        self._hold_start = None
        self._best_approach = 0.0
        self._seen, found = self._view()
        self._search_count = int(self._seen.sum())
        self._state = 1 if found else 0
        self._total_reward = self._score()

    def _view(self) -> tuple[NDArray[np.bool_], bool]:
        """至少两段桶沿可见，避免只看到一个边角就判定发现。"""
        grid, rim = self._visible_points(self._grid, self.d.geom_xpos[self._rim_ids], self._rim_ids)
        return grid, bool(rim.sum() >= 2)

    def _score(self) -> float:
        if self._state == 1:
            trash = self.d.body("trash")
            up = trash.xmat.reshape(3, 3)[:, 2]
            target = trash.xpos + self._rim_height * up + [0, 0, 0.06]
            fixed = self.d.geom("fixed_jaw_sph_tip1").xpos
            moving = self.d.geom("moving_jaw_sph_tip1").xpos
            distance = float(np.linalg.norm((fixed + moving) / 2 - target))
            self._best_approach = max(self._best_approach, 0.8 / (1 + 10 * distance))

            # 与投放任务衔接，桶口朝上，夹爪俯角约 1.2 弧度。
            q = self.d.qpos
            aligned = abs(q[1:4].sum() - 1.2) <= 0.15 and abs(q[4]) <= 0.15
            cube = self.d.geom(f"{self.target_color}_geom")
            if distance <= 0.01 and up[2] >= 0.98 and aligned and self._slip_speed(cube) <= 0.015:
                if self._hold_start is None:
                    self._hold_start = self.current_step
                if self.is_terminal():
                    return 2.0
            else:
                self._hold_start = None
        else:
            self._hold_start = None
        return 0.2 * (self._search_count / self._seen.size) + self._best_approach

    def reward(self) -> float:
        """搜索和接近按增量计分，目标越界或脱手时只扣一次分。"""
        if self._state == 3:
            return 0.0
        cube = self.d.geom(f"{self.target_color}_geom")
        axis = self.d.geom("moving_jaw_sph_tip1").xpos - self.d.geom("fixed_jaw_sph_tip1").xpos
        if not self._grasped(cube, axis / max(np.linalg.norm(axis), 1e-6)):
            self._state = 3
            penalty = self._out_of_reach_penalty if self._out_of_reach() else self._drop_penalty
            self._total_reward += penalty
            return penalty

        visible, found = self._view()
        if found:
            self._state = 1
        else:
            self._search_count += int(np.count_nonzero(visible & ~self._seen))
            if self._state == 1:
                self._state = 2
        self._seen |= visible

        previous = self._total_reward
        self._total_reward = max(previous, self._score())
        return self._total_reward - previous

    def is_terminal(self) -> bool:
        return self._state == 3 or (self._hold_start is not None and self.current_step - self._hold_start + 1 >= self._hold_steps)


class PlaceCubeTask(PickCubeEnv):
    """将夹起的立方体，放置到面前的垃圾桶中"""

    _state: int  # 0 夹持，1 已松开，2 稳定落底，3 投放失败
    _total_reward: float
    _settle_start: int | None
    _settle_steps: int = 5
    _tilt_start: int | None
    _tilt_steps: int = 5
    _rim_height: float
    _rim_half_width: float
    _inner_half_width: float
    _miss_penalty: float = -2.0

    def initialize(self, spec: mujoco.MjSpec, **kwargs):
        """夹住目标立方体，指尖停在桶口中心上方 6 厘米。"""
        rim = spec.geom("trash_wall_px_rim")
        target = spec.body("trash").pos.copy()
        target[2] += rim.pos[2] + rim.size[2] + 0.06

        # 减小俯角，让夹爪能到达较远的桶口
        self._move_gripper(spec, opening=0.06, distance=0, target=target, pitch=1.2)
        mujoco.mj_fwdPosition(self.m, self.d)

        # 立方体中心位于指尖内侧 7 毫米，姿态与夹爪一致
        cube = self.d.joint(f"{self.target_color}_joint").qpos
        cube[:3] = target - 0.007 * self.d.site("gripper_frame").xmat.reshape(3, 3)[:, 0]
        cube[3:] = self.d.body("gripper").xquat

        mujoco.mj_fwdPosition(self.m, self.d)
        self._rim_height = rim.pos[2] + rim.size[2]
        wall = spec.geom("trash_wall_px")
        self._rim_half_width = rim.pos[0] - rim.size[0]
        self._inner_half_width = wall.pos[0] - wall.size[0]
        self._state = 0
        self._settle_start = None
        self._tilt_start = None
        self._total_reward = self._score()

    def _score(self) -> float:
        """在桶的局部坐标系中检查方块边界和落底情况。"""
        trash = self.d.body("trash")
        cube = self.d.geom(f"{self.target_color}_geom")
        rotation = trash.xmat.reshape(3, 3)
        center = (cube.xpos - trash.xpos) @ rotation
        extent = np.abs(rotation.T @ cube.xmat.reshape(3, 3)) @ self.m.geom_size[cube.id]
        bottom = center[2] - extent[2]
        # 桶沿比内壁向内突出 2 毫米，方块完全入桶后按内壁判定。
        below = center[2] + extent[2] <= self._rim_height
        half_width = self._inner_half_width if below else self._rim_half_width
        inside = np.all(np.abs(center[:2]) + extent[:2] <= half_width + 0.0005)

        # 松爪后必须确认目标已离开两指，且直接接触桶底。
        fingers = (self.m.body("gripper").id, self.m.body("moving_jaw_so101_v1").id)
        touching = landed = missed = False
        for contact in self.d.contact:
            a, b = contact.geom
            if cube.id not in (a, b) or contact.dist > 0:
                continue
            other = b if a == cube.id else a
            touching |= self.m.geom_bodyid[other] in fingers
            landed |= other == self.m.geom("trash_floor").id
            missed |= other == self.m.geom("ground_floor").id

        # 碰撞瞬间可能同时接触薄桶底和地面，不能将其误判为落在桶外。
        if missed and not landed and not inside and not touching:
            self._state = 3
            return self._out_of_reach_penalty if self._out_of_reach() else self._miss_penalty

        self._state = 0 if touching else 1
        # 短暂晃动只中断落底计时，持续倾斜超过 45° 才判失败。
        if rotation[2, 2] < np.cos(np.pi / 4):
            if self._tilt_start is None:
                self._tilt_start = self.current_step
            if self.current_step - self._tilt_start + 1 >= self._tilt_steps:
                self._state = 3
                return self._miss_penalty
        else:
            self._tilt_start = None
        if rotation[2, 2] < 0.98:
            self._settle_start = None
            return 0.0

        velocity = self.d.joint(f"{self.target_color}_joint").qvel
        still = np.linalg.norm(velocity[:3]) < 0.02 and np.linalg.norm(velocity[3:]) < 1.0
        if below and inside and not touching and landed and not missed and still:
            if self._settle_start is None:
                self._settle_start = self.current_step
            if self.current_step - self._settle_start + 1 >= self._settle_steps:
                self._state = 2
                return 2.0
        else:
            self._settle_start = None

        if not inside or bottom > self._rim_height + 0.06:
            return 0.0
        if touching:
            return 0.5 * float(np.clip((self._rim_height + 0.05 - bottom) / 0.05, 0, 1))
        return 0.8 + 0.7 * float(np.clip((self._rim_height - bottom) / self._rim_height, 0, 1))

    def reward(self) -> float:
        """按下降、松开和入桶进度计分，失败只扣一次。"""
        if self.is_terminal():
            return 0.0
        previous = self._total_reward
        score = self._score()
        self._total_reward = previous + score if self._state == 3 else max(previous, score)
        return self._total_reward - previous

    def is_terminal(self) -> bool:
        return self._state in (2, 3)


gym.register(id="walkbaby/pick_cube", entry_point="walkbaby.tasks.pick_cube:PickCubeEnv")
