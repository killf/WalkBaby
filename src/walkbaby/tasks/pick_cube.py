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
    height: int
    width: int
    max_steps: int
    current_step: int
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
            "qpos": gym.spaces.Box(-np.inf, np.inf, (6,), dtype=np.float64),
            "qvel": gym.spaces.Box(-np.inf, np.inf, (6,), dtype=np.float64),
        })

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed, options=options)

        spec = self.spec.copy()

        self.cubes = []
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        ground_style = self.rng.choice(ground.GROUND_STYLES)
        spec.geom(ground.GROUND_GEOM).material = ground_style

        # 随机选择 1～4 种颜色。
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
    _progress: float = 0.0
    _cost: float = 0.0
    _last_ctrl: NDArray[np.float64] | None
    _motion_step: int
    _jaw_change: float = 0.0
    _strain_steps: int = 0
    _arm: NDArray[np.bool_]
    _floor: int
    _bin_floor: int
    _cubes: set[int]
    _wrong_grasp: bool
    _misplaced: int
    _supported: set[int]
    _in_bin: set[int]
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
    _grip_gap: float
    _grasp_start: int | None
    _last_grasp: int | None

    def __init__(self, env: PickCubeEnv, spec: mujoco.MjSpec) -> None:
        self.env = env
        self._last_ctrl = None
        self._motion_step = env.current_step
        self._arm = env.m.body_rootid[env.m.geom_bodyid] == env.m.body("base").id
        self._floor = env.m.geom("ground_floor").id
        self._bin_floor = env.m.geom("trash_floor").id
        self._cubes = {env.m.geom(f"{name}_geom").id for name in env.cubes}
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
        self._grip_gap = 0.0
        self._grasp_start = None
        self._last_grasp = None
        self._settle_start = None
        self._tilt_start = None
        self._terminal = False
        self._timed_out = False
        self._proximity = 0.0
        self._progress = self.total_reward = self._score()

    @staticmethod
    def _grid(grid, height, mask) -> NDArray[np.float64]:
        x, y = grid
        valid = mask[x, y + 450]
        return np.column_stack((x[valid] / 1000, y[valid] / 1000, np.full(valid.sum(), height)))

    def _motion_cost(self) -> float:
        """按控制步采样动作突变、反向开合、功率、堵转和碰撞。"""
        env = self.env
        d = env.d
        cost = 0.0
        if self._last_ctrl is not None:
            change = (d.ctrl - self._last_ctrl) / np.ptp(env.m.jnt_range[:6], axis=1)
            jump = max(0.0, float(np.abs(change[:5]).max()) - 0.25)
            reversal = max(0.0, -self._jaw_change * change[5] - 0.04)
            self._jaw_change = change[5]
            cost += 0.01 * (jump + reversal)
        self._last_ctrl = d.ctrl.copy()

        power = np.abs(d.actuator_force * d.actuator_velocity).sum()
        cost += 0.002 * max(0.0, power / 25 - 1)
        limits = env.m.actuator_forcerange[:5, 1]
        error = np.abs(d.ctrl[:5] - d.qpos[:5])
        strained = np.any((error > 0.10) & (np.abs(d.actuator_force[:5]) >= 0.95 * limits))
        self._strain_steps = self._strain_steps + 1 if strained else 0
        if self._strain_steps > env.control_hz // 2:
            cost += 0.002

        # 只检查撞地和自碰撞。用接触穿透深度估计冲击，容许指尖轻触桌面。
        a, b = d.contact.geom.T
        arm = self._arm
        hits = (arm[a] & (arm[b] | (b == self._floor))) | (arm[b] & (a == self._floor))
        depth = -d.contact.dist[hits].min(initial=0)
        return float(cost + min(0.2, 10 * max(0.0, depth - 0.0015)))

    def reward(self) -> float:
        """操作进度与可恢复扣分分别计算，只有实际动作代价逐步累积。"""
        if self._terminal or self._timed_out:
            return 0.0
        if self._motion_step != self.env.current_step:
            self._motion_step = self.env.current_step
            self._cost += self._motion_cost()
        previous = self.total_reward
        self._progress = self._score()
        if self._terminal and self._progress < 0:
            self.total_reward = previous + self._failure_penalty
        elif self.env.is_truncated():
            self._timed_out = True
            self.total_reward = -1.0 - self._cost - self._misplaced
        else:
            self.total_reward = self._progress - 0.5 * self._wrong_grasp - self._misplaced - self._cost
        return float(self.total_reward - previous)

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

        held = self._contacts(cube, axis)
        placement = self._placement(cube, gap, tip)
        if self._terminal:
            return placement

        if cube.id in self._supported and cube.id not in self._in_bin and self._out_of_reach(cube.xpos, workspace_mask()):
            self._terminal = True
            return self._failure_penalty

        if self._wrong_grasp:
            self._grasp_start = None
            self._settle_start = None
            if self._last_grasp is None:
                return self._progress
            self._last_grasp = None
            self._best_transport = 0.0
            self._proximity = 0.0
            return 0.3 * float(self._cube_seen.mean()) + self._best_alignment

        # 闭爪时方块可能短暂转动，连续三步双指夹持才给抓取分。
        if held:
            if self._grasp_start is None:
                self._grasp_start = env.current_step
            if env.current_step - self._grasp_start + 1 < 3:
                return self._progress
            if self._last_grasp is None:
                self._proximity = 0.0
            self._grip_gap = gap
            self._last_grasp = env.current_step
            return self._carry(cube, height)

        self._grasp_start = None
        if self._last_grasp is not None and placement > 0:
            return placement

        if self._last_grasp is not None:
            # 忽略一帧接触抖动。真正脱手后保留探索记录，扣回失去的进度。
            if env.current_step - self._last_grasp <= 1:
                return self._progress
            self._last_grasp = None
            self._best_alignment = 0.0
            self._best_transport = 0.0
            self._proximity = 0.0

        return self._search(cube, tip, gap, axis)

    def _contacts(self, cube, axis) -> bool:
        """沿接触法线从下往上追踪支撑，排除仅靠桶壁或侧面相碰的情况。"""
        env = self.env
        left, right, pairs = set(), set(), set()
        supports = set()
        for contact in env.d.contact:
            if contact.dist > 0:
                continue
            a, b = contact.geom
            normal = contact.frame[:3]
            if abs(normal[2]) >= 0.5:
                supports.add((a, b) if normal[2] > 0 else (b, a))
            if a in self._cubes and b in self._cubes:
                pairs.add((a, b))
                continue
            if a in self._cubes:
                a, b, normal = b, a, -normal
            if b not in self._cubes:
                continue
            # 法线由夹指指向方块，只有夹指相向施力才构成夹持。
            body = env.m.geom_bodyid[a]
            offset = (contact.pos - env.d.geom_xpos[b]) @ axis
            if body == self._fingers[0] and offset < -0.005 and normal @ axis > 0.5:
                left.add(b)
            if body == self._fingers[1] and offset > 0.005 and normal @ axis < -0.5:
                right.add(b)

        # 两指也可能分别压住两块相邻的方块。
        multiple = any((a in left and b in right) or (b in left and a in right) for a, b in pairs)
        self._wrong_grasp = multiple or bool((left & right) - {cube.id})
        self._supported = {self._floor}
        self._in_bin = {self._bin_floor}
        trash = env.d.body("trash")
        rotation = trash.xmat.reshape(3, 3)
        for a, b in sorted(supports, key=lambda pair: env.d.geom_xpos[pair[1], 2]):
            if a in self._supported and a != self._bin_floor and (b in self._cubes or b == self._bin_floor):
                self._supported.add(b)
            if a in self._in_bin and b in self._cubes:
                center = (env.d.geom_xpos[b] - trash.xpos) @ rotation
                extent = np.abs(rotation.T @ env.d.geom_xmat[b].reshape(3, 3)) @ env.m.geom_size[b]
                if np.all(np.abs(center[:2]) + extent[:2] <= self._inner_half_width + 0.0005) and center[2] + extent[2] <= self._rim_height + 0.001:
                    self._in_bin.add(b)
        self._misplaced = len(self._in_bin - {self._bin_floor, cube.id})
        return cube.id in left and cube.id in right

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
            score = 0.2 + 0.3 * proximity + self._alignment(cube, offset, gap, axis)
            self._best_alignment = max(self._best_alignment, score)
        return 0.3 * float(self._cube_seen.mean()) + self._best_alignment + self._proximity

    def _alignment(self, cube, delta, gap, axis) -> float:
        """张爪、对准、闭爪分别贡献 0.2、0.5、0.3 分。"""
        env = self.env
        if gap <= 0.005 or gap >= 0.065:
            return 0.0

        # 靠近目标即可学习张爪，指尖间距 32～42 毫米最合适。
        near = float(np.clip((0.10 - np.linalg.norm(delta)) / 0.06, 0, 1))
        opening = min(1.0, (gap - 0.005) / 0.027, (0.065 - gap) / 0.023)
        score = 0.2 * near * opening
        depth, lateral, offset = delta @ env.d.site("gripper_frame").xmat.reshape(3, 3)
        if abs(offset) >= gap / 2:
            return score

        # 用方块在夹持方向的投影宽度估计剩余间隙，适应不同朝向。
        width = 2 * np.abs(axis @ cube.xmat.reshape(3, 3)) @ env.m.geom_size[cube.id]
        error = ((depth + 0.007) / 0.015) ** 2 + (lateral / 0.01) ** 2 + (offset / 0.01) ** 2
        score += 0.5 / (1 + error)
        if error < 1 and gap >= width - 0.002:
            closing = np.clip((0.042 - gap) / (0.042 - width), 0, 1)
            score += 0.3 * closing * (1 - error)
        return float(score)

    def _carry(self, cube, height) -> float:
        """夹稳得 2.5 分，抬高 6 厘米得 4 分，探索和对准桶口最高 6.5 分。"""
        env = self.env
        lift = float(np.clip((height - 0.002) / 0.058, 0, 1))
        rim = self._view(self._trash_points, self._trash_seen, env.d.geom_xpos[self._rim_ids], self._rim_ids)
        if rim.sum() >= 2:
            trash = env.d.body("trash")
            center = trash.xpos + self._rim_height * trash.xmat.reshape(3, 3)[:, 2]
            delta = cube.xpos - center - [0, 0, 0.06]
            distance = np.linalg.norm(delta)
            proximity = 1 / (1 + 10 * float(distance))
            # 靠近桶口后，进一步引导方块中心对准开口。
            centered = 1 / (1 + (np.linalg.norm(delta[:2]) / 0.03) ** 2 + (delta[2] / 0.06) ** 2)
            self._best_transport = max(self._best_transport, 0.2 + 1.3 * proximity)
            self._proximity = 0.2 * min(1.0, 1.8 * proximity) + 0.5 * centered
        # 夹爪与方块在同一空间位置的相对速度，整体搬运不会被误判为滑落。
        jac = np.empty((3, env.m.nv))
        mujoco.mj_jac(env.m, env.d, jac, None, cube.xpos, self._fingers[0])
        velocity = env.d.joint(f"{env.target_color}_joint").qvel[:3]
        slip = np.linalg.norm(velocity - jac @ env.d.qvel)
        # 闭爪时桌面上的方块会旋转，离地后再按相对滑速扣分。
        quality = float(np.clip((0.10 - slip) / 0.08, 0, 1)) if lift > 0 else 1.0
        transport = self._best_transport + self._proximity + 0.3 * float(self._trash_seen.mean())
        score = float(2.0 + quality * (0.5 + lift * (1.5 + transport)))
        # 忽略关节微振，持续降低或偏离时仍然扣回进度。
        return self._progress if 0 < self._progress - score < 0.03 else score

    def _placement(self, cube, gap, tip) -> float:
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
            return self._failure_penalty

        if rotation[2, 2] >= 0.98 and self._out_of_reach(trash.xpos, trash_workspace_mask()) and self._bin_floor in self._supported:
            self._terminal = True
            return self._failure_penalty

        # 只接受本次有效夹持后的投放，碰巧掉进桶里不能完成任务。
        if self._last_grasp is None or self._wrong_grasp:
            return 0.0
        center = (cube.xpos - trash.xpos) @ rotation
        extent = np.abs(rotation.T @ cube.xmat.reshape(3, 3)) @ env.m.geom_size[cube.id]
        bottom = center[2] - extent[2]
        below = center[2] + extent[2] <= self._rim_height + 0.001
        half_width = self._inner_half_width if below else self._rim_half_width
        inside = np.all(np.abs(center[:2]) + extent[:2] <= half_width + 0.0005)
        velocity = env.d.joint(f"{env.target_color}_joint").qvel
        bin_velocity = env.d.joint("trash_joint").qvel
        relative = velocity[:3] - bin_velocity[:3] - np.cross(rotation @ bin_velocity[3:], cube.xpos - trash.xpos)
        stable_bin = np.linalg.norm(bin_velocity[:3]) < 0.02 and np.linalg.norm(bin_velocity[3:]) < 0.5
        if rotation[2, 2] < 0.98 or np.any(np.abs(center[:2]) > half_width):
            self._settle_start = None
            return 0.0
        if bottom >= self._rim_height:
            self._settle_start = None
            # 仅在桶口内、横向运动缓慢时鼓励松爪。按实际开度计分，反复开合不累加。
            opening = gap - self._grip_gap
            safe = stable_bin and np.linalg.norm(relative[:2]) < 0.10 and -0.70 <= relative[2] <= 0.02
            safe = safe and np.linalg.norm(cube.xpos - tip) <= 0.04
            if inside and safe and opening > 0.002 and bottom <= self._rim_height + 0.12:
                return 6.5 + 0.5 * min(1.0, (opening - 0.002) / 0.018)
            return min(self._progress, 7.0) if relative[2] < -0.01 else 0.0

        touching = any(c.dist <= 0 and cube.id in c.geom and
                       any(env.m.geom_bodyid[g] in self._fingers for g in c.geom) for c in env.d.contact)
        landed = cube.id in self._in_bin
        on_floor = any(c.dist <= 0 and cube.id in c.geom and self._bin_floor in c.geom for c in env.d.contact)
        missed = cube.id in self._supported
        still = np.linalg.norm(relative) < 0.02 and np.linalg.norm(velocity[3:]) < 1.0
        if touching or not landed or missed or not still or not stable_bin:
            self._settle_start = None
        elif self._settle_start is None:
            self._settle_start = env.current_step
        elif env.current_step - self._settle_start + 1 >= self._settle_steps:
            self._terminal = True
            elapsed = env.current_step / env.control_hz
            return 10.0 + self._time_bonus * max(0.0, 1 - elapsed / self._bonus_seconds)

        if touching or (missed and not on_floor):
            return 0.0
        # 碰撞时可能短暂同时接触地面和桶底，只中断稳定计时。
        if not inside:
            return self._progress if on_floor or relative[2] < 0 else 0.0
        if missed:
            return self._progress
        # 最低点进入桶内后按深度计分。
        depth = float(np.clip(1 - bottom / self._rim_height, 0, 1))
        return max(self._progress, 7.0 + depth) if landed else 7.0 + depth


gym.register(id="walkbaby/pick_cube", entry_point="walkbaby.tasks.pick_cube:PickCubeEnv")
