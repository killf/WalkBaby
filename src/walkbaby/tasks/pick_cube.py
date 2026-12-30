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

DEFAULT_DELTA_RAD = 0.2


class PickCubeEnv(gym.Env):
    """按目标颜色拾取立方体并投入垃圾桶。"""

    m: mujoco.MjModel
    d: mujoco.MjData
    r: mujoco.Renderer | None
    height: int
    width: int
    max_steps: int
    current_step: int
    control_hz: int = 25
    target_color: str
    task_reward: "PickCubeReward"

    def __init__(self, height=480, width=640, *, offsamples=None, max_steps=control_hz * 60, reward_mode="sparse",
                 delta_rad: float | None = None):
        if reward_mode != "sparse":
            raise ValueError("仅支持 sparse 里程碑奖励")
        if max_steps < 1:
            raise ValueError("max_steps 必须为正")
        self.offsamples = offsamples
        self.rng: np.random.Generator = np.random.default_rng()
        self.height = height
        self.width = width
        self.cubes: list[str] = []
        self.max_steps = max_steps
        self.delta_rad = delta_rad
        self.current_step = 0
        self.r = None
        self._camera = mujoco.MjvCamera()
        self._camera.type = mujoco.mjtCamera.mjCAMERA_FIXED
        self._camera.fixedcamid = so101.CAMERA_WRIST_ID
        self._scene_option = mujoco.MjvOption()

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
        if self.offsamples is not None:
            self.m.vis.quality.offsamples = self.offsamples
        self.d = mujoco.MjData(self.m)
        self.target_color = self.rng.choice(self.cubes)
        self.current_step = 0
        self.initialize(spec=spec)
        if self.r is None:
            self.r = mujoco.Renderer(self.m, height=self.height, width=self.width)

        return self._observe(), {}

    @property
    def delta_rad(self) -> float | None:
        return self._delta_rad

    @delta_rad.setter
    def delta_rad(self, value: float | None):
        if value is not None and (not np.isfinite(value) or value <= 0):
            raise ValueError("delta_rad 必须为有限正数")
        self._delta_rad = value

    def step(self, action):
        """按 25 Hz 更新六个关节目标。旧策略和直接调用环境的脚本可沿用绝对控制。"""
        low, high = self.m.jnt_range[:6, 0], self.m.jnt_range[:6, 1]
        if self.delta_rad is None:
            self.d.ctrl[:] = (action + 1) * (high - low) / 2 + low
        else:
            # 直接以限位后的目标为基准。重置和手动设置起始姿态时无需额外同步积分器。
            delta = np.clip(action, -1.0, 1.0) * self.delta_rad
            ctrl_low, ctrl_high = self.m.actuator_ctrlrange.T
            self.d.ctrl[:] = np.clip(self.d.ctrl + delta, np.maximum(low, ctrl_low), np.minimum(high, ctrl_high))
        mujoco.mj_step(self.m, self.d, int(1 / self.m.opt.timestep / self.control_hz))
        mujoco.mj_fwdPosition(self.m, self.d)

        self.current_step += 1
        reward = self.reward()
        return self._observe(), reward, self.is_terminal(), self.is_truncated(), {}

    def render(self) -> np.ndarray:
        """渲染并获取腕部相机所看到的画面，格式：rgb"""
        # 各局共用同一套网格和纹理。重用渲染上下文，按本局模型更新场景几何。
        if self.r is None:
            raise RuntimeError("渲染前请先调用 reset()")
        mujoco.mjv_updateScene(self.m, self.d, self._scene_option, None, self._camera,
                               mujoco.mjtCatBit.mjCAT_ALL, self.r.scene)
        return self.r.render()

    def _observe(self):
        """获取每个关节的广义坐标和广义速度"""
        return {"qpos": self.d.qpos[:6].copy(), "qvel": self.d.qvel[:6].copy()}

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
        if self.r is not None:
            self.r.close()
            self.r = None
        if hasattr(self, "d"):
            del self.m, self.d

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
    """V7 里程碑奖励。每步只结算进度变化和新增异常。"""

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
    _floor: int
    _bin_floor: int
    _cubes: set[int]
    _wrong_grasp: bool
    _misplaced: int
    _supported: set[int]
    _in_bin: set[int]
    end_reason: str | None

    def __init__(self, env: PickCubeEnv, spec: mujoco.MjSpec) -> None:
        self.env = env
        self._last_reward_step = env.current_step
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

        self.stage = "search_cube"
        self.abnormal_cost = 0.0
        self._last_seen: int | None = None
        self._grip_gap = 0.0
        self._grasp_start = None
        self._last_grasp = None
        self._above_bin = False
        self._settle_start = None
        self._tilt_start = None
        self.end_reason = None
        self.lifted = False
        self._lift_streak = 0
        self._last_lift_step = -1
        self.progress = self._score()

    @property
    def total_reward(self) -> float:
        """当前净分。回合累计奖励等于终点净分减去起点净分。"""
        return self.progress - self.abnormal_cost

    def reward(self) -> float:
        if self.end_reason is not None or self.env.current_step == self._last_reward_step:
            return 0.0
        self._last_reward_step = self.env.current_step
        previous = self.total_reward
        was_wrong, misplaced = self._wrong_grasp, self._misplaced
        self.progress = self._score()
        self.abnormal_cost += 0.5 * int(self._wrong_grasp and not was_wrong)
        self.abnormal_cost += max(0, self._misplaced - misplaced)
        if self.is_terminal():
            self.stage = self.end_reason
            if self.end_reason != "success":
                self.abnormal_cost += 1.0
                self.progress = 0.0
        elif self.env.is_truncated():
            self.end_reason = "timeout"
        return self.total_reward - previous

    def is_terminal(self) -> bool:
        return self.end_reason not in (None, "timeout")

    def _score(self) -> float:
        env = self.env
        cube = env.d.geom(f"{env.target_color}_geom")
        # 可见性是独立的观测指标，夹持、释放和终止帧也需要更新。
        corners = (self._corners * env.m.geom_size[cube.id]) @ cube.xmat.reshape(3, 3).T
        target = self._view(np.vstack((cube.xpos, cube.xpos + corners)), cube.id)
        if target[0] or target[1:].sum() >= 2:
            self._last_seen = env.current_step
        fixed = env.d.geom("fixed_jaw_sph_tip1").xpos
        moving = env.d.geom("moving_jaw_sph_tip1").xpos
        gap = np.linalg.norm(moving - fixed)
        axis = (moving - fixed) / max(gap, 1e-6)
        tip = (fixed + moving) / 2
        height = cube.xpos[2] - np.abs(cube.xmat[6:]) @ env.m.geom_size[cube.id]

        held = self._contacts(cube, axis)
        releasing = self._placement(cube, gap, tip)
        if self.is_terminal():
            return 7.0 if self.end_reason == "success" else 0.0
        if cube.id in self._supported and cube.id not in self._in_bin and self._out_of_reach(cube.xpos, workspace_mask()):
            self.end_reason = "cube_out_of_reach"
            return 0.0

        if self._wrong_grasp:
            self._grasp_start = self._settle_start = self._last_grasp = None
            self.stage = "wrong_grasp"
            return 0.0

        if held:
            # 连续三步正确双指夹持才确认抓取。
            if self._grasp_start is None:
                self._grasp_start = env.current_step
            if env.current_step - self._grasp_start + 1 < 3:
                return self._search(cube, tip) if self._last_grasp is None else self.progress
            self._grip_gap = gap
            self._last_grasp = env.current_step
            return self._carry(cube, height)

        self._grasp_start = None
        if self._last_grasp is not None:
            if releasing:
                self.stage = "release"
                return self.progress
            # 忽略单帧接触抖动。真正脱手后按当前视野重新判定。
            if env.current_step - self._last_grasp <= 1:
                return self.progress
            self._last_grasp = None
        return self._search(cube, tip)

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

    def _view(self, points, geom_ids) -> NDArray[np.bool_]:
        """只判断视锥内的目标采样点，遮挡射线必须首先命中目标几何体。"""
        camera = self.env.d.cam(so101.CAMERA_WRIST_ID)
        rays = points - camera.xpos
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
            visible[indices] = hit == np.broadcast_to(geom_ids, len(points))[indices]
        return visible

    def _search(self, cube, tip) -> float:
        if self._last_seen != self.env.current_step:
            self.stage = "search_cube"
            return 0.0
        near = np.linalg.norm(cube.xpos - tip) <= 0.04
        self.stage = "grasp" if near else "approach"
        return 2.0 if near else 1.0

    def _carry(self, cube, height) -> float:
        """只有当前稳定抬起后，才计算发现桶口和对准的进度。"""
        env = self.env
        # 夹爪与方块在同一空间位置的相对速度，整体搬运不会被误判为滑落。
        jac = np.empty((3, env.m.nv))
        mujoco.mj_jac(env.m, env.d, jac, None, cube.xpos, self._fingers[0])
        velocity = env.d.joint(f"{env.target_color}_joint").qvel[:3]
        slip = np.linalg.norm(velocity - jac @ env.d.qvel)
        # 仅统计正确双指夹持、方块底部离地至少 3 cm 且没有明显滑落的连续 5 帧。
        if height >= 0.03 and slip <= 0.06 and env.current_step != self._last_lift_step:
            self._lift_streak = self._lift_streak + 1 if env.current_step == self._last_lift_step + 1 else 1
            self._last_lift_step = env.current_step
            if self._lift_streak >= 5:
                self.lifted = True
        self.stage = "search_bin"
        if self._last_lift_step != env.current_step or self._lift_streak < 5:
            return 3.0
        rim = self._view(env.d.geom_xpos[self._rim_ids], self._rim_ids)
        if rim.sum() < 2:
            return 4.0
        self.stage = "transport"
        return 6.0 if self._above_bin else 5.0

    def _placement(self, cube, gap, tip) -> bool:
        """更新桶的安全和落底判定，返回是否仍处于有效释放过程。"""
        env = self.env
        trash = env.d.body("trash")
        rotation = trash.xmat.reshape(3, 3)
        # 桶轴偏离竖直方向超过 45° 才计时，回正后重新计时。
        if rotation[2, 2] >= np.cos(np.pi / 4):
            self._tilt_start = None
        elif self._tilt_start is None:
            self._tilt_start = env.current_step
        elif env.current_step - self._tilt_start + 1 >= self._tilt_steps:
            self.end_reason = "trash_tipped"
            return False

        if rotation[2, 2] >= 0.98 and self._out_of_reach(trash.xpos, trash_workspace_mask()) and self._bin_floor in self._supported:
            self.end_reason = "trash_out_of_reach"
            return False

        # 只接受本次有效夹持后的投放，碰巧掉进桶里不能完成任务。
        if self._last_grasp is None or self._wrong_grasp:
            return False
        center = (cube.xpos - trash.xpos) @ rotation
        extent = np.abs(rotation.T @ cube.xmat.reshape(3, 3)) @ env.m.geom_size[cube.id]
        bottom = center[2] - extent[2]
        below = center[2] + extent[2] <= self._rim_height + 0.001
        half_width = self._inner_half_width if below else self._rim_half_width
        inside = np.all(np.abs(center[:2]) + extent[:2] <= half_width + 0.0005)
        self._above_bin = bool(inside and rotation[2, 2] >= 0.98 and self._rim_height <= bottom <= self._rim_height + 0.12)
        velocity = env.d.joint(f"{env.target_color}_joint").qvel
        bin_velocity = env.d.joint("trash_joint").qvel
        relative = velocity[:3] - bin_velocity[:3] - np.cross(rotation @ bin_velocity[3:], cube.xpos - trash.xpos)
        stable_bin = np.linalg.norm(bin_velocity[:3]) < 0.02 and np.linalg.norm(bin_velocity[3:]) < 0.5
        if rotation[2, 2] < 0.98 or np.any(np.abs(center[:2]) > half_width):
            self._settle_start = None
            return False
        if bottom >= self._rim_height:
            self._settle_start = None
            # 桶口上方安全松爪或方块仍在下落时，保持此前的进度。
            opening = gap - self._grip_gap
            safe = stable_bin and np.linalg.norm(relative[:2]) < 0.10 and -0.70 <= relative[2] <= 0.02
            safe = safe and np.linalg.norm(cube.xpos - tip) <= 0.04
            return bool(relative[2] < -0.01 or (self._above_bin and safe and opening > 0.002))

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
            self.end_reason = "success"
            return True

        if touching or (missed and not on_floor):
            return False
        return bool(inside or on_floor or relative[2] < 0)


gym.register(id="walkbaby/pick_cube", entry_point="walkbaby.tasks.pick_cube:PickCubeEnv")
