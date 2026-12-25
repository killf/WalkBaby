"""按指定颜色寻找、抓取、搬运和投放立方体。"""
import gymnasium as gym
import mujoco
import numpy as np
from numpy.typing import NDArray

from walkbaby.scene import ground
from walkbaby.scene import so101
from walkbaby.scene.pick_cube import CUBE_COLORS
from walkbaby.scene.pick_cube import SCENE_XML
from walkbaby.scene.pick_cube import trash_workspace_mask
from walkbaby.scene.pick_cube import workspace_mask

__all__ = ["PickCubeEnv"]


class PickCubeEnv(gym.Env):
    """按目标颜色拾取立方体并投入垃圾桶。"""

    m: mujoco.MjModel
    d: mujoco.MjData
    r: mujoco.Renderer
    control_hz: int = 25
    target_color: str
    task_reward: "PickCubeReward"

    def __init__(self, height=480, width=640, **kwargs):
        self.rng: np.random.Generator = np.random.default_rng()
        self.height = height
        self.width = width
        self.cubes: list[str] = []
        self.max_steps = kwargs.get("max_steps", self.control_hz * 60)
        self.current_step = 0

        self.spec: mujoco.MjSpec = mujoco.MjSpec.from_file(str(SCENE_XML), {})
        self.action_space = gym.spaces.Box(-1, 1, (6,))
        self.observation_space = gym.spaces.Dict({
            "qpos": gym.spaces.Box(-1, 1, (6,)),
            "qvel": gym.spaces.Box(-1, 1, (6,)),
        })

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed, options=options)

        spec = self.spec.copy()

        self.cubes = []
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        ground_style = self.rng.choice(ground.GROUND_STYLES)
        spec.geom(ground.GROUND_GEOM).material = ground_style

        # 随机选择 1～4 种颜色，确保包含指定目标。
        n_cube = self.rng.integers(1, len(CUBE_COLORS) + 1)
        cube_colors = self.rng.choice(list(CUBE_COLORS.keys()), n_cube, False)

        spec.delete(spec.body("cube"))
        cube_class = spec.find_default("task_cube")
        for color in cube_colors:
            cube: mujoco.MjsBody = spec.worldbody.add_body(name=f"{color}_cube")
            cube.add_freejoint(name=f"{color}_cube_joint")
            cube.add_geom(cube_class, name=f"{color}_cube_geom", rgba=CUBE_COLORS[color])
            self.cubes.append(f"{color}_cube")

        spec = self._layout(spec)

        self.m = spec.compile(None)
        self.d = mujoco.MjData(self.m)
        self.target_color = self.rng.choice(self.cubes)
        self.current_step = 0
        self.initialize(spec=spec)
        self.r = mujoco.Renderer(self.m, height=self.height, width=self.width)

        return self._observe(), {}

    def step(self, action):
        """将归一化动作映射为关节角度，按 25 Hz 推进仿真。"""
        low, high = self.m.jnt_range[:6, 0], self.m.jnt_range[:6, 1]

        self.d.ctrl[:] = (action + 1) * (high - low) / 2 + low
        mujoco.mj_step(self.m, self.d, int(1 / self.m.opt.timestep / self.control_hz))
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
        cube_sites = workspace_mask()[x, y + 450]
        trash_sites = trash_workspace_mask()[x, y + 450]
        occupied = np.zeros_like(cube_sites)
        x, y = x / 1000, y / 1000

        # 2. 先摆垃圾桶，再摆立方体。按半对角线预留旋转空间
        edge = np.minimum.reduce([x - 0.15, 0.32 - x, 0.2 - np.abs(y)])
        cube_r = 0.01 * np.sqrt(2)
        for name in ["trash", *self.cubes]:
            r = 0.051 * np.sqrt(2) if name == "trash" else cube_r
            sites = trash_sites if name == "trash" else cube_sites
            i, j = self.rng.choice(np.argwhere(sites & ~occupied & (edge >= r)))
            body = spec.body(name)
            body.pos = (x[i, j], y[i, j], 0 if name == "trash" else 0.01)
            angle = self.rng.uniform(0, 2 * np.pi)
            body.quat = (np.cos(angle / 2), 0, 0, np.sin(angle / 2))

            # 3. 标记下一个立方体不能放的位置，物体之间至少留 1 厘米
            occupied[np.hypot(x - x[i, j], y - y[i, j]) < r + cube_r + 0.01] = True

        return spec

    def close(self):
        self.r.close()
        del self.m, self.d, self.r

    def initialize(self, spec: mujoco.MjSpec, **kwargs) -> None:
        mujoco.mj_forward(self.m, self.d)
        self.task_reward = PickCubeReward(self, spec)

    def reward(self) -> float:
        return self.task_reward.reward()

    def is_terminal(self) -> bool:
        return self.task_reward.is_terminal()

    def is_truncated(self) -> bool:
        return self.current_step >= self.max_steps and not self.is_terminal()


class PickCubeReward:
    """一回合一个实例。掉落后允许回退，成功得 10 分，提前完成另有时间奖励。"""

    env: PickCubeEnv
    _groups: NDArray[np.uint8] = mujoco.MjvOption().geomgroup.copy()
    _corners: NDArray[np.float64] = np.mgrid[-1:2:2, -1:2:2, -1:2:2].reshape(3, -1).T * 0.95
    _fingers: tuple[int, int]
    _rim_ids: NDArray[np.int32]
    _rim_height: float
    _rim_half_width: float
    _inner_half_width: float
    _settle_steps: int = 5
    _tilt_steps: int = 5
    _failure_penalty: float = -10.0
    _time_bonus: float = 2.0
    _bonus_seconds: float = 30.0
    total_reward: float = 0.0
    _terminal: bool
    _timed_out: bool
    _proximity: float
    _settle_start: int | None
    _tilt_start: int | None
    _cube_points: NDArray[np.float64]
    _trash_points: NDArray[np.float64]
    _cube_seen: NDArray[np.bool_]
    _trash_seen: NDArray[np.bool_]
    _best_alignment: float
    _best_transport: float
    _grasp_start: int | None
    _last_grasp: int | None

    def __init__(self, env: PickCubeEnv, spec: mujoco.MjSpec) -> None:
        self.env = env
        self._fingers = (env.m.body("gripper").id, env.m.body("moving_jaw_so101_v1").id)
        rim = spec.geom("trash_wall_px_rim")
        wall = spec.geom("trash_wall_px")
        self._rim_height = rim.pos[2] + rim.size[2]
        self._rim_half_width = rim.pos[0] - rim.size[0]
        self._inner_half_width = wall.pos[0] - wall.size[0]
        self._rim_ids = np.array([env.m.geom(f"trash_wall_{side}_rim").id for side in ("px", "nx", "py", "ny")], dtype=np.int32)

        # 仅统计布局范围内、机械臂可达的采样点。
        self._cube_points = self._grid(np.mgrid[165:306:20, -180:181:20], 0.01, workspace_mask())
        self._trash_points = self._grid(np.mgrid[225:246:5, -125:126:5], self._rim_height, trash_workspace_mask())
        self._cube_seen = np.zeros(len(self._cube_points), dtype=bool)
        self._trash_seen = np.zeros(len(self._trash_points), dtype=bool)
        self._best_alignment = 0.0
        self._best_transport = 0.0
        self._grasp_start = None
        self._last_grasp = None
        self._settle_start = None
        self._tilt_start = None
        self._terminal = False
        self._timed_out = False
        self._proximity = 0.0
        self.total_reward = self._score()

    @staticmethod
    def _grid(grid, height, mask) -> NDArray[np.float64]:
        x, y = grid
        valid = mask[x, y + 450]
        return np.column_stack((x[valid] / 1000, y[valid] / 1000, np.full(valid.sum(), height)))

    def reward(self) -> float:
        """以初始视野为基线，每步只返回进度变化。"""
        if self._terminal or self._timed_out:
            return 0.0
        previous = self.total_reward
        self.total_reward = self._score()
        if self.env.is_truncated():
            # 超时撤回未完成的进度，成功或失败恰好发生在最后一步时优先结算。
            self._timed_out = True
            self.total_reward = -1.0
        return self.total_reward - previous

    def is_terminal(self) -> bool:
        return self._terminal

    def _score(self) -> float:
        env = self.env
        cube = env.d.geom(f"{env.target_color}_geom")
        fixed = env.d.geom("fixed_jaw_sph_tip1").xpos
        moving = env.d.geom("moving_jaw_sph_tip1").xpos
        gap = np.linalg.norm(moving - fixed)
        axis = (moving - fixed) / max(gap, 1e-6)
        tip = (fixed + moving) / 2
        height = cube.xpos[2] - np.abs(cube.xmat[6:]) @ env.m.geom_size[cube.id]

        placement = self._placement(cube)
        if self._terminal:
            return placement

        # 闭爪时方块可能短暂转动，连续三步双指夹持才给抓取分。
        if self._grasped(cube, axis):
            if self._grasp_start is None:
                self._grasp_start = env.current_step
            if env.current_step - self._grasp_start + 1 < 3:
                return self.total_reward
            if self._last_grasp is None:
                self._proximity = 0.0
            self._last_grasp = env.current_step
            return self._carry(cube, height)

        self._grasp_start = None
        if self._last_grasp is not None and placement > 0:
            return max(self.total_reward, placement)

        # 可达掩码仅适用于桌面，空中搬运可以经过边界之外。
        if height <= 0.002 and self._out_of_reach(cube.xpos, workspace_mask()) and self._grounded(cube.id):
            self._terminal = True
            return self.total_reward + self._failure_penalty

        if self._last_grasp is not None:
            # 忽略一帧接触抖动。真正脱手后保留探索记录，扣回失去的进度。
            if env.current_step - self._last_grasp <= 1:
                return self.total_reward
            self._last_grasp = None
            self._best_alignment = 0.0
            self._best_transport = 0.0
            self._proximity = 0.0

        return self._search(cube, tip, gap, axis)

    def _grounded(self, geom_id: int) -> bool:
        floor = self.env.m.geom("ground_floor").id
        return any(c.dist <= 0 and floor in c.geom and geom_id in c.geom for c in self.env.d.contact)

    @staticmethod
    def _out_of_reach(position, mask) -> bool:
        # 目标中心周围预留 2 毫米容差，避免边界抖动导致误罚。
        x, y = np.rint(position[:2] * 1000).astype(int)
        y += 450
        inside = 0 <= x < mask.shape[0] and 0 <= y < mask.shape[1]
        return not inside or not mask[max(0, x - 2):x + 3, max(0, y - 2):y + 3].any()

    def _view(self, grid, seen, points, geom_ids) -> NDArray[np.bool_]:
        """只检测未探索网格的遮挡，每步重新判断目标可见性。"""
        unseen = np.flatnonzero(~seen)
        grid = grid[unseen]
        camera = self.env.d.cam(so101.CAMERA_WRIST_ID)
        rays = np.vstack((grid, points)) - camera.xpos

        # 只对视锥内的点检测遮挡。
        x, y, z = (rays @ camera.xmat.reshape(3, 3)).T
        h = -z * np.tan(np.deg2rad(self.env.m.cam_fovy[camera.id] / 2))
        visible = (np.abs(x) < h * self.env.width / self.env.height) & (np.abs(y) < h)
        indices = np.flatnonzero(visible)
        if indices.size:
            vectors = rays[indices]
            lengths = np.linalg.norm(vectors, axis=1)
            vectors /= lengths[:, None]
            hit = np.empty(indices.size, dtype=np.int32)
            depth = np.empty(indices.size)
            mujoco.mj_multiRay(
                self.env.m, self.env.d, camera.xpos, vectors.ravel(), self._groups, True,
                self.env.m.cam_bodyid[camera.id], hit, depth, None, indices.size, lengths.max(),
            )
            # 网格只需无遮挡，目标射线则必须命中对应的几何体。
            n = np.searchsorted(indices, len(grid))
            visible[indices[:n]] = (depth[:n] < 0) | (depth[:n] >= lengths[:n])
            expected = np.broadcast_to(geom_ids, len(points))
            visible[indices[n:]] = hit[n:] == expected[indices[n:] - len(grid)]

        seen[unseen] = visible[:len(grid)]
        return visible[len(grid):]

    def _grasped(self, cube, axis) -> bool:
        """两指必须分别接触目标中心的两侧，排除单指推碰和压在顶面。"""
        fixed, moving = self._fingers
        left = right = False
        for contact in self.env.d.contact:
            a, b = contact.geom
            if cube.id not in (a, b) or contact.dist > 0:
                continue
            body = self.env.m.geom_bodyid[b if a == cube.id else a]
            # 将接触法线统一为从夹爪指向方块，要求两侧相向施力。
            normal = contact.frame[:3] if b == cube.id else -contact.frame[:3]
            offset = (contact.pos - cube.xpos) @ axis
            left |= body == fixed and offset < -0.005 and normal @ axis > 0.5
            right |= body == moving and offset > 0.005 and normal @ axis < -0.5
        return bool(left and right)

    def _search(self, cube, tip, gap, axis) -> float:
        """新视野和最佳对准程度分别计分，遮挡期间不使用目标距离。"""
        corners = (self._corners * self.env.m.geom_size[cube.id]) @ cube.xmat.reshape(3, 3).T
        points = np.vstack((cube.xpos, cube.xpos + corners))
        target = self._view(self._cube_points, self._cube_seen, points, cube.id)
        if target[0] or target[1:].sum() >= 2:
            offset = cube.xpos - tip
            distance = np.linalg.norm(offset + [0, 0, 0.03])
            # 留出 0.2 分跟随当前距离，后退后重新靠近也有反馈。近处留出闭爪空间。
            proximity = 1 / (1 + 10 * float(distance))
            self._proximity = 0.2 * min(1.0, 1.4 * proximity)
            score = 0.6 * proximity + self._alignment(offset, gap, axis)
            self._best_alignment = max(self._best_alignment, score)
        return 0.2 * float(self._cube_seen.mean()) + self._best_alignment + self._proximity

    def _alignment(self, delta, gap, axis) -> float:
        env = self.env
        if gap <= 0.005 or gap >= 0.065:
            return 0.0
        for name in env.cubes:
            if name != env.target_color and self._grasped(env.d.geom(f"{name}_geom"), axis):
                return 0.0
        # 指尖间距 32～42 毫米可容纳旋转后的方块，过度张开则降分。
        opening = min(1.0, (gap - 0.005) / 0.027, (0.065 - gap) / 0.023)
        frame = env.d.site("gripper_frame").xmat.reshape(3, 3)
        depth, lateral, offset = delta @ frame
        if abs(offset) >= gap / 2:
            return 0.0
        # 目标中心位于指尖内侧 7 毫米。
        error = ((depth + 0.007) / 0.015) ** 2 + (lateral / 0.01) ** 2 + (offset / 0.01) ** 2
        return float(opening / (1 + error))

    def _carry(self, cube, height) -> float:
        """夹住得 2 分，抬高 6 厘米得 4 分，探索并靠近桶口最高 6 分。"""
        env = self.env
        lift = float(np.clip(height / 0.06, 0, 1))
        rim = self._view(self._trash_points, self._trash_seen, env.d.geom_xpos[self._rim_ids], self._rim_ids)
        approach = 0.0
        if rim.sum() >= 2:
            trash = env.d.body("trash")
            center = trash.xpos + self._rim_height * trash.xmat.reshape(3, 3)[:, 2]
            distance = np.linalg.norm(cube.xpos - center - [0, 0, 0.06])
            proximity = 1 / (1 + 10 * float(distance))
            self._proximity = 0.2 * lift * min(1.0, 1.8 * proximity)
            approach = 1.6 * proximity
        self._best_transport = max(self._best_transport, lift * (2.0 + approach))
        return 2.0 + self._best_transport + lift * 0.2 * float(self._trash_seen.mean()) + self._proximity

    def _placement(self, cube) -> float:
        """按桶内坐标判断松爪和落底，连续稳定 5 步才成功。"""
        env = self.env
        trash = env.d.body("trash")
        rotation = trash.xmat.reshape(3, 3)
        # 桶轴偏离竖直方向超过 45° 才计时，回正后重新计时。
        if rotation[2, 2] >= np.cos(np.pi / 4):
            self._tilt_start = None
        elif self._tilt_start is None:
            self._tilt_start = env.current_step
        elif env.current_step - self._tilt_start + 1 >= self._tilt_steps:
            self._terminal = True
            return self.total_reward + self._failure_penalty

        if rotation[2, 2] >= 0.98 and self._out_of_reach(trash.xpos, trash_workspace_mask()) and self._grounded(env.m.geom("trash_floor").id):
            self._terminal = True
            return self.total_reward + self._failure_penalty

        # 只接受本次有效夹持后的投放，碰巧掉进桶里不能完成任务。
        if self._last_grasp is None:
            return 0.0
        center = (cube.xpos - trash.xpos) @ rotation
        extent = np.abs(rotation.T @ cube.xmat.reshape(3, 3)) @ env.m.geom_size[cube.id]
        bottom = center[2] - extent[2]
        below = center[2] + extent[2] <= self._rim_height
        half_width = self._inner_half_width if below else self._rim_half_width
        inside = np.all(np.abs(center[:2]) + extent[:2] <= half_width + 0.0005)
        velocity = env.d.joint(f"{env.target_color}_joint").qvel
        if rotation[2, 2] < 0.98 or np.any(np.abs(center[:2]) > half_width):
            self._settle_start = None
            return 0.0
        if bottom >= self._rim_height:
            # 高处释放或擦过桶沿时，中心在桶口内且仍在下落就保留进度。
            self._settle_start = None
            return self.total_reward if velocity[2] < 0 else 0.0

        # 松爪后必须确认目标已离开两指，且直接接触桶底。
        touching = landed = missed = False
        for contact in env.d.contact:
            a, b = contact.geom
            if cube.id not in (a, b) or contact.dist > 0:
                continue
            other = b if a == cube.id else a
            touching |= env.m.geom_bodyid[other] in self._fingers
            landed |= other == env.m.geom("trash_floor").id
            missed |= other == env.m.geom("ground_floor").id

        still = np.linalg.norm(velocity[:3]) < 0.02 and np.linalg.norm(velocity[3:]) < 1.0
        if not inside or not below or touching or not landed or missed or not still:
            self._settle_start = None
        elif self._settle_start is None:
            self._settle_start = env.current_step
        elif env.current_step - self._settle_start + 1 >= self._settle_steps:
            self._terminal = True
            elapsed = env.current_step / env.control_hz
            return 10.0 + self._time_bonus * max(0.0, 1 - elapsed / self._bonus_seconds)

        if touching or (missed and not landed):
            return 0.0
        # 碰撞时可能短暂同时接触地面和桶底，只中断稳定计时。
        if not inside:
            return self.total_reward if landed or velocity[2] < 0 else 0.0
        if missed:
            return self.total_reward
        # 最低点进入桶内后按深度计分。
        depth = float(np.clip(1 - bottom / self._rim_height, 0, 1))
        return 6.0 + 1.5 * depth


gym.register(id="walkbaby/pick_cube", entry_point="walkbaby.tasks.pick_cube:PickCubeEnv")
