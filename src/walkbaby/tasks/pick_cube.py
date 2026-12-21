"""把立方体从地面捡起来，放进旁边的垃圾桶。

场景里有四种颜色的立方体和一个垃圾桶。指令指定颜色，位置随场景抽取，所以只看状态的
策略做不出这个任务：腕部相机是承重的。actor 看到图像和机械臂自身的状态，只有 critic
被告知立方体在哪里。

环境是一个 Gymnasium 环境，注册为 ``gym_walkbaby/pick_cube``，观测用 Gymnasium 和
LeRobot 共有的词汇：``agent_pos``、``pixels``，以及调用方自己加进来的
``environment_state``。

环境创建时抽一次场景，也可以随时再抽。复位不抽场景：它只把已经在模型里的场景恢复成
初始状态。步进不复位：回合结束时由调用方调用 ``reset()``。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from dataclasses import field
from dataclasses import replace

import gymnasium as gym
import mujoco
import numpy as np

from walkbaby import scene
from walkbaby.scene import RGBA
from walkbaby.scene import CubeSpec
from walkbaby.scene import TrashSpec
from walkbaby.scene import so101

##
# 调好的常量。
##

DECIMATION = 8  # (1/240) 秒 x 8 = 1/30 秒一个策略步：正好 30 Hz。

EPISODE_LENGTH_S = 10.0

APPROACH_CURRICULUM: tuple[tuple[float, float, float], ...] = ((0.00, 0.10, 1.00), (0.50, 0.07, 0.70), (0.80, 0.05, 0.45))

LIFT_HEIGHT = 0.03  # 立方体抬离地面多少就算抬满了，单位米。

PLACE_STD = 0.08
JOINT_VEL_LIMIT = 2.0  # 关节速度惩罚的铰链阈值，单位 rad/s。

MAX_RELATIVE_TARGET = 0.05
"""一个控制步里，关节目标离实测位置最多能走多远，单位弧度。

LeRobot 的 so_follower 每发一步命令都把目标限速在离实测位置 ``max_relative_target``
之内（``ensure_safe_goal_position``），真机这样，训练环境就得这样。部署侧的驱动必须
设成同一个值（驱动用角度：2.86 度）。

限速还是 SAC 能起步的前提：没有它，动作噪声每 1/30 秒就能把目标甩掉大半段行程，机械
臂只能满速乱挥，状态转移全是噪声。0.05 rad 是伺服能力的 30%，伺服跟得上。
"""

CONTACT_FORCE_LIMIT = 10.0  # 结束回合所需的夹爪压地力，单位牛顿。

FLOOR_HEIGHT = -0.05  # 立方体掉到地面以下多少就算掉落。

JOINT_POS_NOISE = 0.01
JOINT_VEL_NOISE = 1.5  # actor 本体感受上的均匀观测噪声，单位分别是弧度和弧度/秒。


CUBE_POSITION_RANGE = ((0.13, 0.22), (-0.16, -0.03))  # 抽取立方体中心的方框，单位米，世界系。

CUBE_YAW_RANGE = (-0.1, 0.1)  # ±0.1 rad。钳口方向要落在棱面法线的 25 度以内才夹得住。

TRASH_POSITION_RANGE = ((0.15, 0.23), (0.05, 0.15))  # 垃圾桶在立方体的 +y 一侧，两者不重叠。

JOINT_VEL_CURRICULUM: tuple[tuple[int, float], ...] = ((0, 0.01), (25_000, 0.1), (50_000, 1.0))
"""``(环境步数, 权重)`` 阶段表：平滑惩罚在技能学会之后才逐步加大。"""

REWARD_WEIGHTS: dict[str, float] = {
    "search": 0.25,
    "reach": 1.0,
    "approach": 1.0,
    "grasp": 0.5,
    "lift": 1.0,
    "place": 1.0,
    "success": 10.0,
    "action_rate": 0.01,
    "joint_pos_limits": 10.0,
    "joint_vel_hinge": JOINT_VEL_CURRICULUM[0][1],
}
"""每个权重都是正的，惩罚项本身返回 <= 0。"""

REWARD_TERMS = ("search", "reach", "approach", "grasp", "lift", "place", "success")  # 子任务可以计分的正奖励项。

PENALTY_TERMS = ("action_rate", "joint_pos_limits", "joint_vel_hinge")  # 惩罚项：目标里永远带着，项本身返回 <= 0。

CAUSES = ("success", "cube_dropped", "ee_workspace_collision", "nan")  # ``info["causes"]`` 的键。

assert set(REWARD_TERMS) | set(PENALTY_TERMS) == set(REWARD_WEIGHTS)
"""每一项要么是奖励，要么是惩罚，没有第三种。"""


def subtask_reward(rewards: dict[str, float], terms: tuple[str, ...]) -> float:
    """一个阶段拿到的标量奖励：它自己的正项，加上全部惩罚项。

    别的阶段的正项不计入，所以策略没法去刷一个属于别人的、更便宜的姿态。
    """
    return sum(rewards[name] for name in terms) + sum(rewards[name] for name in PENALTY_TERMS)


FINGERTIP_FRICTION_RANGES = {0: ("uniform", 0.3, 1.5), 1: ("log_uniform", 1e-4, 2e-2), 2: ("log_uniform", 1e-5, 5e-3)}
"""指尖 geom 的滑动、旋转和滚动摩擦。"""


@dataclass(frozen=True)
class RandomizationConfig:
    """场景最多能漂多远。域随机化一直开着，这里是各项的范围。

    范围取自 docs/task-design/pick-cube.md 第 9 节。
    """

    cube_position: tuple[tuple[float, float], tuple[float, float]] = CUBE_POSITION_RANGE
    cube_yaw: tuple[float, float] = CUBE_YAW_RANGE
    trash_position: tuple[tuple[float, float], tuple[float, float]] = TRASH_POSITION_RANGE
    cube_size_offset: tuple[float, float] = (-0.0001, 0.0001)
    trash_size: tuple[float, float] = (0.085, 0.095)
    trash_hue: tuple[float, float] = (-10.0, 10.0)
    ground_style: tuple[str, ...] = scene.STYLES
    robot_hue: tuple[float, float] = (-10.0, 10.0)


@dataclass(frozen=True)
class PickCubeConfig:
    """某一次运行想从任务里得到什么。"""

    cube: CubeSpec = field(default_factory=CubeSpec)
    trash: TrashSpec = field(default_factory=TrashSpec)
    robot_color: RGBA | None = (0.8, 0.8, 0.8, 1.0)
    image_size: tuple[int, int] = (128, 96)  # 腕部相机的画面：高 128 像素，宽 96 像素。
    target_color: str | None = None
    randomization: RandomizationConfig = field(default_factory=RandomizationConfig)


class PickCubeEnv(gym.Env):
    """一个拾取立方体的环境：一条机械臂、四个不同颜色的立方体、一个垃圾桶。

    它掌管模型、物理、相机和回合记账，也掌管这个任务自己的奖励、终止条件和随机化。
    ``info`` 里带着加权后的奖励项和结束条件，训练器据此打日志，并为某一个子任务计分。
    """

    metadata = {"render_fps": 30, "render_modes": []}

    def __init__(self, config: PickCubeConfig | None = None, *, seed: int = 0, render: bool = True):
        self.config = config if config is not None else PickCubeConfig()
        if self.config.target_color is not None and self.config.target_color not in scene.COLORS:
            raise ValueError(f"未知目标颜色：{self.config.target_color}")
        self.rng = np.random.default_rng(seed)

        self.model = scene.build_model()
        self.data = mujoco.MjData(self.model)
        self.renderer = scene.CameraRenderer(self.model, self.data, so101.WRIST_CAMERA, *self.config.image_size) if render else None
        self.max_episode_steps = round(EPISODE_LENGTH_S / (DECIMATION * self.model.opt.timestep))
        self._action = np.zeros(self.action_dim)
        self._previous_action = np.zeros(self.action_dim)
        self._step_count = 0

        arm = so101.ids(self.model)
        self._joint_qpos, self._joint_dof = arm["qpos"], arm["dof"]
        self._actuators = arm["actuators"]
        self._limits = self.model.jnt_range[arm["joints"]]
        self._home = np.array([so101.HOME_JOINT_POS[joint] for joint in so101.ALL_JOINTS])

        self._camera = self.model.cam(so101.WRIST_CAMERA).id
        self._visible_groups = mujoco.MjvOption().geomgroup.copy()
        self._visible_groups[scene.RENDER_GROUP_HIDDEN] = 0
        self._trash_body = self._id(mujoco.mjtObj.mjOBJ_BODY, scene.TRASH_BODY)
        self._fixed_jaw = self._id(mujoco.mjtObj.mjOBJ_BODY, so101.FIXED_JAW_BODY)
        self._moving_jaw = self._id(mujoco.mjtObj.mjOBJ_BODY, so101.MOVING_JAW_BODY)
        self._grasp_site = self._id(mujoco.mjtObj.mjOBJ_SITE, so101.PINCH_SITE)
        self._collision_sensors = self._sensor_names(scene.COLLISION_SENSOR_PREFIX)
        self._fingertips = self._fingertip_geoms()

        self.joint_vel_weight = JOINT_VEL_CURRICULUM[0][1]
        self.approach_std, self.align_std = APPROACH_CURRICULUM[0][1:]

        height, width = self.config.image_size
        spaces: dict[str, gym.Space] = {"agent_pos": gym.spaces.Box(-np.inf, np.inf, (self.state_dim,), np.float32)}
        if render:
            spaces["pixels"] = gym.spaces.Dict({"wrist_cam": gym.spaces.Box(0, 255, (height, width, 3), np.uint8)})
        self.observation_space = gym.spaces.Dict(spaces)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (self.action_dim,), np.float32)
        self._max_episode_steps = self.max_episode_steps  # 回合上限，LeRobot 的工具在这里找它。

        self.randomize_scene()
        self.reset()

    ##
    # 模型里的查找。
    ##

    def _id(self, kind: mujoco.mjtObj, name: str) -> int:
        """按名字取模型里的下标。"""
        return scene.id_of(self.model, kind, name)

    def _sensor_names(self, prefix: str) -> tuple[str, ...]:
        names = [mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_SENSOR, i) for i in range(self.model.nsensor)]
        return tuple(n for n in names if n is not None and n.startswith(prefix))

    def _sensor_data(self, name: str) -> np.ndarray:
        sensor = self._id(mujoco.mjtObj.mjOBJ_SENSOR, name)
        start = int(self.model.sensor_adr[sensor])
        return self.data.sensordata[start : start + int(self.model.sensor_dim[sensor])]

    def _fingertip_geoms(self) -> np.ndarray:
        pattern = re.compile(so101.FINGERTIP_GEOMS)
        ids = []
        for geom in range(self.model.ngeom):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, geom) or ""
            if pattern.fullmatch(name.rsplit("/", 1)[-1]):
                ids.append(geom)
        assert ids, f"没有 geom 匹配 {so101.FINGERTIP_GEOMS!r}"
        return np.array(ids, dtype=np.intp)

    def _pinched(self) -> bool:
        """立方体是不是被两片钳口真正夹住了。

        只碰到一个角不算：两片钳口推立方体的方向得大致相反，才是两边对着夹。角上
        的接触夹不住东西，一抬手就掉了——实测斜着压上去正是这样。
        """
        pushes: dict[int, list[np.ndarray]] = {}
        for contact in self.data.contact[: self.data.ncon]:
            for jaw, other in ((contact.geom1, contact.geom2), (contact.geom2, contact.geom1)):
                body = int(self.model.geom_bodyid[jaw])
                if body not in (self._fixed_jaw, self._moving_jaw):
                    continue
                if self.model.geom_bodyid[other] != self._target_body:
                    continue
                # 接触法线从 geom1 指向 geom2，翻成「钳口推立方体」的方向。
                normal = contact.frame[:3] * (1.0 if jaw == contact.geom1 else -1.0)
                pushes.setdefault(body, []).append(normal)
        if self._fixed_jaw not in pushes or self._moving_jaw not in pushes:
            return False
        first = np.mean(pushes[self._fixed_jaw], axis=0)
        second = np.mean(pushes[self._moving_jaw], axis=0)
        return bool(first @ second < -0.5)

    def _closing_direction(self) -> np.ndarray:
        """钳口合拢的方向，也就是夹爪 body 的 x 轴在世界系里的方向。

        立方体立在地面上，钳口必须横着合过去；斜着压上去只会压到立方体的一个角。
        """
        return self.data.xmat[self._fixed_jaw].reshape(3, 3)[:, 0]

    def _face_skew(self) -> float:
        """钳口方向和立方体棱面法线的夹角，单位弧度。

        钳口要对着立方体的某一面合过去。斜着压上去只会压到棱上：实测夹角 25 度以内
        3/3 夹得住，30 度起 8/9 夹不住。立方体的棱面法线本来就是水平的，所以这一项
        顺带管住了"钳口要横平"。
        """
        direction = self._closing_direction()
        axes = self.data.xmat[self._target_body].reshape(3, 3)
        aligned = max(abs(direction @ axes[:, 0]), abs(direction @ axes[:, 1]))
        return float(np.arccos(np.clip(aligned, 0.0, 1.0)))

    ##
    # 随机化。
    ##

    def _randomize_fingertip_friction(self) -> None:
        """抽一次指尖摩擦，写成绝对值。"""
        for axis, (kind, low, high) in FINGERTIP_FRICTION_RANGES.items():
            if kind == "uniform":
                values = self.rng.uniform(low, high, len(self._fingertips))
            else:
                values = np.exp(self.rng.uniform(np.log(low), np.log(high), len(self._fingertips)))
            self.model.geom_friction[self._fingertips, axis] = values

    def randomize_scene(self) -> None:
        """抽一个场景并写进模型。

        这是场景唯一会变的地方。状态不动：立方体的位姿在状态里，所以 ``reset()``
        必须跟在它后面。
        """
        base = self.config
        randomization = base.randomization
        self._randomize_fingertip_friction()

        # 固定种子时只改变指令不改变画面；每种颜色都有同样的位置分布。
        sampled = str(self.rng.choice(scene.COLORS))
        self.target_color = base.target_color or sampled
        self._target_body = self.model.body(f"cube_{self.target_color}").id
        self._cube_qpos = int(self.model.joint(f"cube_{self.target_color}_joint").qposadr[0])
        self._cube = replace(base.cube, size=base.cube.size + self._uniform(randomization.cube_size_offset))
        low, high = np.array(randomization.cube_position).T
        pairs = np.triu_indices(len(scene.COLORS), k=1)
        for _ in range(1000):
            positions = self.rng.uniform(low, high, (len(scene.COLORS), 2))
            if np.linalg.norm(positions[pairs[0]] - positions[pairs[1]], axis=1).min() >= 2 * self._cube.size:
                break
        else:
            raise ValueError("立方体区域不足，无法无重叠地摆放四个立方体")
        for name, xy in zip(scene.COLORS, positions, strict=True):
            scene.draw_cube(self.model, name, self._cube, xy, self._uniform(randomization.cube_yaw))

        self._trash: TrashSpec = replace(
            base.trash,
            position=tuple(self._uniform(span) for span in randomization.trash_position),
            inner=self._uniform(randomization.trash_size),
            color=scene.shift_hue(base.trash.color, self._uniform(randomization.trash_hue)),
        )

        style = str(self.rng.choice(randomization.ground_style))
        robot_color = scene.shift_hue(base.robot_color, self._uniform(randomization.robot_hue)) if base.robot_color else None
        scene.draw_scene(self.model, self._trash, style, robot_color)

    def _uniform(self, span: tuple[float, float]) -> float:
        return float(self.rng.uniform(*span))

    ##
    # 回合控制。
    ##

    def reset(self, seed: int | None = None, options: dict | None = None) -> tuple[dict[str, np.ndarray], dict[str, float]]:
        """开始一个新回合，返回它的第一个观测。

        场景保持原样：只有状态被恢复。
        """
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self._reset_episode()
        self._step_count = 0
        return self._observe(), {}

    def _targets(self, action: np.ndarray) -> np.ndarray:
        """动作变成关节的目标角。

        动作是归一化的：0 是 HOME，+1 是这个关节的上限，-1 是下限。每个关节按自己
        的行程缩放——行程差别很大，夹爪要合到 20 mm 立方体的宽度，手臂要转过去够立方体
        和垃圾桶。用一把固定的尺子量所有关节的话，夹爪停在 38 mm 合不住立方体，手臂在
        12 个抽样位置里有 7 个够不到立方体、9 个垃圾桶位置里有 7 个够不到桶沿。
        """
        low, high = self._limits[:, 0], self._limits[:, 1]
        scale = np.where(action >= 0, high - self._home, self._home - low)
        return np.clip(self._home + action * scale, low, high)

    def _limited(self, goal: np.ndarray) -> np.ndarray:
        """发给电机的目标离实测位置不能超过 ``MAX_RELATIVE_TARGET``。

        照抄 LeRobot 驱动的 ``ensure_safe_goal_position``：它每一步都把目标限速在离实测
        位置 ``max_relative_target`` 之内。
        """
        position = self.data.qpos[self._joint_qpos]
        return np.clip(goal, position - MAX_RELATIVE_TARGET, position + MAX_RELATIVE_TARGET)

    def _action_for(self, targets: np.ndarray) -> np.ndarray:
        """``_targets`` 的逆：一组关节目标角，换成对应的动作。

        部署侧要知道这套换算，反过来也要能把目标角写成动作。
        """
        low, high = self._limits[:, 0], self._limits[:, 1]
        scale = np.where(targets >= self._home, high - self._home, self._home - low)
        return np.clip((targets - self._home) / scale, -1.0, 1.0)

    def step(self, action: np.ndarray) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, object]]:
        """推进一步策略。动作是归一化的关节目标。"""
        self._previous_action[:] = self._action
        self._action[:] = action
        self.data.ctrl[self._actuators] = self._limited(self._targets(action))
        return self._finish_step()

    def step_idle(self) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, object]]:
        """推进一步策略，但不给机械臂下指令。

        执行器保持上一次收到的控制量，所以机械臂守住自己的姿态：viewer 就是这样推的。
        """
        return self._finish_step()

    def _finish_step(self) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, object]]:
        """把物理往前推，并汇报这一步做了什么。"""
        # 正向计算跑在最后一个子步之后，接触传感器读到的才是机械臂真正的状态。
        mujoco.mj_step(self.model, self.data, nstep=DECIMATION)
        mujoco.mj_forward(self.model, self.data)
        self._step_count += 1

        diagnostics = self._diagnostics()
        rewards = self._reward_terms(diagnostics)
        causes = self._termination_causes(success=bool(rewards["success"]))
        terminated = any(causes.values())
        truncated = self._step_count >= self.max_episode_steps
        info = {"rewards": rewards, "causes": causes, "diagnostics": diagnostics}
        return self._observe(), float(sum(rewards.values())), terminated, truncated, info

    def set_iteration(self, iteration: int, total: int = 100_000) -> None:
        """告诉任务训练走到第几个环境步了，课程表据此改惩罚的权重和接近的尺度。

        ``total`` 是这次运行的总步数：接近的尺度按进度比例收紧，跑多长都走得完。
        """
        weight = JOINT_VEL_CURRICULUM[0][1]
        for step, candidate in JOINT_VEL_CURRICULUM:
            if iteration >= step:
                weight = candidate
        self.joint_vel_weight = weight
        progress = iteration / max(total, 1)
        self.approach_std, self.align_std = APPROACH_CURRICULUM[0][1:]
        for fraction, distance, angle in APPROACH_CURRICULUM:
            if progress >= fraction:
                self.approach_std, self.align_std = distance, angle

    def _reset_episode(self) -> None:
        """把机械臂放回 HOME 姿态，把立方体放回它出发的地方。"""
        # qpos0 包含本场景所有立方体和桶的位姿，重置也清掉自由刚体的速度。
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self._joint_qpos] = self._home
        self.data.ctrl[self._actuators] = self._home
        mujoco.mj_forward(self.model, self.data)
        self._action[:] = 0.0
        self._previous_action[:] = 0.0

    ##
    # 接触。
    ##

    def _contacts(self, names: tuple[str, ...]) -> np.ndarray:
        """接触传感器的读数，每个传感器一行。"""
        return np.stack([self._sensor_data(name) for name in names])

    ##
    # 奖励。每个奖励项返回 >= 0，每个惩罚项返回 <= 0。
    ##

    def _reward_terms(self, diagnostics: dict[str, float]) -> dict[str, float]:
        """当前这一步的加权奖励项。

        ``lift`` 和 ``place`` 只在夹爪咬着立方体时才付，所以把它推着走一分钱不给。
        """
        cube = self.data.xpos[self._target_body]
        # 抓着：两片钳口对着夹住立方体。
        grasp = float(self._pinched())
        approach_error = diagnostics["pinch_distance"] ** 2
        # 钳口方向和立方体棱面法线的夹角。
        skew = diagnostics["skew"]
        # 立方体抬离地面多少。躺在地上的高度是 0，抬起来才开始算。
        height = max(0.0, cube[2] - self._cube.size / 2.0)
        # 目标点：桶沿上方、垃圾桶正上方，立方体得被举到这个高度才能被放进去。
        local = self._trash_rotation.T @ (cube - self.data.xpos[self._trash_body])
        clearance = local[2] - scene.trash_top(self.model) - self._cube.size / 2
        place_error = local[:2] @ local[:2] + clearance**2
        # 远处有连续引导，只有夹住目标、越过桶沿且对准净开口才超过 carry 阈值。
        over_opening = clearance >= 0 and max(abs(local[:2])) < (scene.trash_width(self.model) - self._cube.size) / 2
        position = self.data.qpos[self._joint_qpos]
        velocity = self.data.qvel[self._joint_dof]
        terms = {
            # 视野外也有转向信号，但找不到目标或只对准干扰物时不能过关。
            "search": (1 + diagnostics["camera_cos"]) / 4 + diagnostics["target_visible"] / 2,
            "reach": float(diagnostics["target_visible"] * np.exp(-((diagnostics["aim_error"] / self._cube.size) ** 2))),
            # 贴近并对齐钳口是抓取阶段的目标，不是搜索阶段的完成条件。
            "approach": float(np.exp(-approach_error / self.approach_std**2 - (skew / self.align_std) ** 2)),
            # 两片钳口同时夹住立方体时是 1.0。
            "grasp": grasp,
            # 立方体抬离地面的高度，以抓到为前提。躺在地上是 0 分，推着走一分钱不给。
            "lift": float(min(1.0, height / LIFT_HEIGHT) * grasp),
            # 立方体到目标点的距离，以抓到为前提。
            "place": float(np.exp(-place_error / PLACE_STD**2) * grasp * (1.0 if over_opening else 0.5)),
            # 立方体确实掉进垃圾桶时是 1.0。
            "success": float(not grasp and self._inside_trash()),
            # 相邻两步之间动作变化的平方和。
            "action_rate": -float(np.sum(np.square(self._action - self._previous_action))),
            # 关节超出行程的范围，按关节求和。
            "joint_pos_limits": -float(np.sum(np.maximum(self._limits[:, 0] - position, 0.0) + np.maximum(position - self._limits[:, 1], 0.0))),
            # 关节超出速度阈值的部分，按关节求和。
            "joint_vel_hinge": -float(np.sum(np.maximum(np.abs(velocity) - JOINT_VEL_LIMIT, 0.0))),
        }
        weights = {**REWARD_WEIGHTS, "joint_vel_hinge": self.joint_vel_weight}
        return {name: value * weights[name] for name, value in terms.items()}

    def _target_visible(self, ray: np.ndarray) -> bool:
        """目标中心必须在腕相机视锥内，且视线首先撞到目标，而不是手指或干扰物。"""
        camera = self._camera
        x, y, z = self.data.cam_xmat[camera].reshape(3, 3).T @ ray
        height, width = self.config.image_size
        half = -z * np.tan(np.deg2rad(self.model.cam_fovy[camera]) / 2)
        if abs(y) >= half or abs(x) >= half * width / height:
            return False
        geom = np.empty(1, dtype=np.int32)
        # 镜头本身包围光心，不参与遮挡；碰撞代理也不出现在 RGB 中。
        mujoco.mj_ray(
            self.model,
            self.data,
            self.data.cam_xpos[camera],
            ray / np.linalg.norm(ray),
            self._visible_groups,
            True,
            self.model.cam_bodyid[camera],
            geom,
        )
        return bool(geom[0] >= 0 and self.model.geom_bodyid[geom[0]] == self._target_body)

    def _diagnostics(self) -> dict[str, float]:
        """视线、爪尖指向和钳口闭合方向是三个不同的量，仅用于奖励与日志。"""
        cube = self.data.xpos[self._target_body]
        ray = cube - self.data.cam_xpos[self._camera]
        optical = -self.data.cam_xmat[self._camera].reshape(3, 3)[:, 2]
        cosine = np.clip(optical @ ray / max(np.linalg.norm(ray), 1e-9), -1, 1)
        pinch = self.data.site_xpos[self._grasp_site]
        forward = pinch - self.data.xpos[self._fixed_jaw]
        forward /= np.linalg.norm(forward)
        delta = cube - pinch
        # 到从爪尖向前延伸的射线的距离，不是到无限直线的距离。
        miss = np.linalg.norm(delta - max(0.0, delta @ forward) * forward)
        return {
            "camera_cos": float(cosine),
            "target_visible": float(self._target_visible(ray)),
            "aim_error": float(miss),
            "pinch_distance": float(np.linalg.norm(delta)),
            "skew": self._face_skew(),
        }

    ##
    # 终止。
    ##

    @property
    def _trash_rotation(self) -> np.ndarray:
        return self.data.xmat[self._trash_body].reshape(3, 3)

    def _inside_trash(self) -> bool:
        """在桶的实时局部坐标系检查立方体中心；翻倒的桶不算投放。"""
        rotation = self._trash_rotation
        if rotation[2, 2] <= np.sqrt(0.5):  # 桶轴偏离竖直方向至少 45°
            return False
        x, y, z = rotation.T @ (self.data.xpos[self._target_body] - self.data.xpos[self._trash_body])
        return bool(max(abs(x), abs(y)) < scene.trash_width(self.model) / 2 and scene.trash_bottom(self.model) < z < scene.trash_top(self.model))

    def _termination_causes(self, *, success: bool) -> dict[str, bool]:
        """此刻哪些结束条件成立。"""
        cube = self.data.xpos[self._target_body]
        forces = np.linalg.norm(self._contacts(self._collision_sensors), axis=-1)
        return {
            "success": success,
            "cube_dropped": bool(cube[2] < FLOOR_HEIGHT),
            "ee_workspace_collision": bool(forces.max() > CONTACT_FORCE_LIMIT),
            "nan": not bool(np.isfinite(self.data.qpos).all()),
        }

    ##
    # 观测。
    ##

    def _proprioception(self) -> np.ndarray:
        """机械臂自己的状态：位置、速度、上一次的动作、末端位姿。


        末端位姿是夹持点的世界坐标和钳口的朝向。它是本体感觉，不含立方体的任何信息，
        所以相机仍然是找到立方体的唯一渠道。但少了它，策略就只能从关节角反推正运动学
        再隐式做逆运动学——那是几万个样本学不出来的负担，策略只会一直乱挥。
        """
        position = self.data.qpos[self._joint_qpos] - self._home
        velocity = self.data.qvel[self._joint_dof]
        position = position + self.rng.uniform(-JOINT_POS_NOISE, JOINT_POS_NOISE, position.shape)
        velocity = velocity + self.rng.uniform(-JOINT_VEL_NOISE, JOINT_VEL_NOISE, velocity.shape)
        pose = np.concatenate([self.data.site_xpos[self._grasp_site], self._closing_direction()])
        return np.concatenate([position, velocity, self._action, pose])

    @property
    def action_dim(self) -> int:
        return len(so101.ALL_JOINTS)

    @property
    def _trash_x(self) -> np.ndarray:
        """垃圾桶的实时水平位置。它是自由刚体，会被夹爪推走。"""
        return self.data.xpos[self._trash_body][:2]

    @property
    def state_dim(self) -> int:
        """关节位置、速度、上一次的动作，加上末端位姿。"""
        return 3 * len(so101.ALL_JOINTS) + 6

    def _observe(self) -> dict[str, np.ndarray]:
        """观测，用 Gymnasium 和 LeRobot 共有的词汇。

        ``agent_pos`` 是 actor 自己的状态，``pixels`` 是腕部相机。
        """
        observation = {"agent_pos": self._proprioception().astype(np.float32)}
        if self.renderer is not None:
            observation["pixels"] = {"wrist_cam": self.renderer.render()}
        return observation

    @property
    def critic_state(self) -> np.ndarray:
        """特权观测：立方体在世界里的位置。

        actor 永远看不到它，否则相机就不再是承重的了。critic 看得到：值函数多知道一件事
        就估得准一点，而策略该学的还是策略该学的。
        """
        return self.data.xpos[self._target_body].astype(np.float32)

    @property
    def critic_state_dim(self) -> int:
        return 3

    def close(self) -> None:
        if self.renderer is not None:
            self.renderer.close()


TASK_NAME = "pick_cube"  # 任务自己的名字：gym id 的后半段。

GYM_ID = f"gym_walkbaby/{TASK_NAME}"  # LeRobot 的工具靠这个 id 把这个环境建出来。

if GYM_ID not in gym.registry:
    gym.register(id=GYM_ID, entry_point="walkbaby.tasks.pick_cube:PickCubeEnv")
