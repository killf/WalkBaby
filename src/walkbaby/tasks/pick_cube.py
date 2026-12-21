"""按指定颜色寻找、抓取、搬运和投放立方体。"""

from __future__ import annotations

import re
from dataclasses import dataclass
from dataclasses import field
from dataclasses import replace

import gymnasium as gym
import mujoco
import numpy as np

from walkbaby.scene import RENDER_GROUP_HIDDEN
from walkbaby.scene import RGBA
from walkbaby.scene import CameraRenderer
from walkbaby.scene import pick_cube as scene
from walkbaby.scene import shift_hue
from walkbaby.scene import so101
from walkbaby.scene.pick_cube import COLORS
from walkbaby.scene.pick_cube import CubeSpec
from walkbaby.scene.pick_cube import TrashSpec
from walkbaby.tasks import Task

DECIMATION = 8  # (1/240) 秒 x 8 = 1/30 秒一个策略步：正好 30 Hz。

MAX_RELATIVE_TARGET = 0.05
"""一个控制步里，关节目标离实测位置最多能走多远，单位弧度。

LeRobot 的 so_follower 每发一步命令都把目标限速在离实测位置 ``max_relative_target``
之内（``ensure_safe_goal_position``），真机这样，训练环境就得这样。部署侧的驱动必须
设成同一个值（驱动用角度：2.86 度）。

限速还是 SAC 能起步的前提：没有它，动作噪声每 1/30 秒就能把目标甩掉大半段行程，机械
臂只能满速乱挥，状态转移全是噪声。0.05 rad 是伺服能力的 30%，伺服跟得上。
"""

JOINT_POS_NOISE = 0.01
JOINT_VEL_NOISE = 1.5  # actor 本体感受上的均匀观测噪声，单位分别是弧度和弧度/秒。


CONTACT_FORCE_LIMIT = 10.0  # 结束回合所需的夹爪压地力，单位牛顿。

FLOOR_HEIGHT = -0.05  # 立方体掉到地面以下多少就算掉落。

CAUSES = ("success", "cube_dropped", "ee_workspace_collision", "nan")  # ``info["causes"]`` 的键。


EPISODE_LENGTH_S = 10.0

CUBE_POSITION_RANGE = ((0.13, 0.22), (-0.16, -0.03))  # 抽取立方体中心的方框，单位米，世界系。

CUBE_YAW_RANGE = (-0.1, 0.1)  # ±0.1 rad。钳口方向要落在棱面法线的 25 度以内才夹得住。

TRASH_POSITION_RANGE = ((0.15, 0.23), (0.05, 0.15))  # 垃圾桶在立方体的 +y 一侧，两者不重叠。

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
    """拾取场景的机械臂控制、仿真、观测和几何测量。"""

    metadata = {"render_fps": 30, "render_modes": []}

    def __init__(self, config: PickCubeConfig | None = None, *, seed: int = 0, render: bool = True):
        self.config = config if config is not None else PickCubeConfig()
        if self.config.target_color is not None and self.config.target_color not in COLORS:
            raise ValueError(f"未知目标颜色：{self.config.target_color}")
        image_size = self.config.image_size
        self.model = scene.build_model()
        self.rng = np.random.default_rng(seed)

        self.data = mujoco.MjData(self.model)
        self.renderer = CameraRenderer(self.model, self.data, so101.WRIST_CAMERA, *image_size) if render else None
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
        self._visible_groups[RENDER_GROUP_HIDDEN] = 0
        self._fixed_jaw = self.model.body(so101.FIXED_JAW_BODY).id
        self._moving_jaw = self.model.body(so101.MOVING_JAW_BODY).id
        self._grasp_site = self.model.site(so101.PINCH_SITE).id
        height, width = image_size
        spaces: dict[str, gym.Space] = {"agent_pos": gym.spaces.Box(-np.inf, np.inf, (self.state_dim,), np.float32)}
        if render:
            spaces["pixels"] = gym.spaces.Dict({"wrist_cam": gym.spaces.Box(0, 255, (height, width, 3), np.uint8)})
        self.observation_space = gym.spaces.Dict(spaces)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (self.action_dim,), np.float32)
        self._max_episode_steps = self.max_episode_steps  # 回合上限，LeRobot 的工具在这里找它。

        self.image_size = image_size
        self._trash_body = self.model.body(scene.TRASH_BODY).id
        self._collision_sensors = self._sensor_names(scene.COLLISION_SENSOR_PREFIX)
        self._fingertips = self._fingertip_geoms()

        self.randomize_scene()

    def _sensor_names(self, prefix: str) -> tuple[str, ...]:
        names = [mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_SENSOR, i) for i in range(self.model.nsensor)]
        return tuple(n for n in names if n is not None and n.startswith(prefix))

    def _fingertip_geoms(self) -> np.ndarray:
        pattern = re.compile(so101.FINGERTIP_GEOMS)
        ids = []
        for geom in range(self.model.ngeom):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, geom) or ""
            if pattern.fullmatch(name.rsplit("/", 1)[-1]):
                ids.append(geom)
        assert ids, f"没有 geom 匹配 {so101.FINGERTIP_GEOMS!r}"
        return np.array(ids, dtype=np.intp)

    def _closing_direction(self) -> np.ndarray:
        """钳口合拢的方向，也就是夹爪 body 的 x 轴在世界系里的方向。

        它与腕相机的光轴不同。
        """
        return self.data.xmat[self._fixed_jaw].reshape(3, 3)[:, 0]

    def _targets(self, action: np.ndarray) -> np.ndarray:
        """动作变成关节的目标角。

        0 是 HOME，+1 是该关节的上限，-1 是下限。每个关节在 HOME 两侧分别缩放。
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

    def _command(self, action: np.ndarray) -> None:
        """推进一步策略。动作是归一化的关节目标。"""
        self._previous_action[:] = self._action
        self._action[:] = action
        self.data.ctrl[self._actuators] = self._limited(self._targets(action))

    def _move_to(self, pose: np.ndarray, steps: int) -> None:
        """独立任务初始化时按真实限速运动，不消耗策略步数。"""
        for _ in range(steps):
            self.data.ctrl[self._actuators] = self._limited(pose)
            mujoco.mj_step(self.model, self.data, nstep=DECIMATION)
        mujoco.mj_forward(self.model, self.data)

    def _advance(self) -> None:
        # 正向计算跑在最后一个子步之后，接触传感器读到的才是机械臂真正的状态。
        mujoco.mj_step(self.model, self.data, nstep=DECIMATION)
        mujoco.mj_forward(self.model, self.data)
        self._step_count += 1

    def _reset_episode(self, seed: int | None) -> None:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self._step_count = 0
        # qpos0 包含本场景中自由刚体的初始位姿，重置也清掉自由刚体的速度。
        mujoco.mj_resetData(self.model, self.data)
        self._action[:] = 0.0
        self._previous_action[:] = 0.0

    def _contacts(self, names: tuple[str, ...]) -> np.ndarray:
        """接触传感器的读数，每个传感器一行。"""
        return np.stack([self.data.sensor(name).data for name in names])

    def _proprioception(self) -> np.ndarray:
        """机械臂自己的状态：位置、速度、上一次的动作、末端位姿。

        末端位姿是夹持点的世界坐标和钳口的朝向。它是本体感觉，不含任务目标的信息，
        所以相机仍然是找到目标的唯一渠道。但少了它，策略就只能从关节角反推正运动学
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

    def close(self) -> None:
        if self.renderer is not None:
            self.renderer.close()

    def _select_target(self, color: str) -> None:
        self.target_color = color
        self._target_body = self.model.body(f"cube_{self.target_color}").id
        self._cube_qpos = int(self.model.joint(f"cube_{self.target_color}_joint").qposadr[0])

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

    def _target_visible(self, ray: np.ndarray) -> bool:
        """目标中心必须在腕相机视锥内，且视线首先撞到目标，而不是手指或干扰物。"""
        camera = self._camera
        x, y, z = self.data.cam_xmat[camera].reshape(3, 3).T @ ray
        height, width = self.image_size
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

    @property
    def _trash_x(self) -> np.ndarray:
        """垃圾桶的实时水平位置。它是自由刚体，会被夹爪推走。"""
        return self.data.xpos[self._trash_body][:2]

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

    def randomize_scene(self) -> None:
        model, rng, base, fingertips = self.model, self.rng, self.config, self._fingertips

        def uniform(span: tuple[float, float]) -> float:
            return float(rng.uniform(*span))

        randomization = base.randomization
        for axis, (kind, low, high) in FINGERTIP_FRICTION_RANGES.items():
            if kind == "uniform":
                values = rng.uniform(low, high, len(fingertips))
            else:
                values = np.exp(rng.uniform(np.log(low), np.log(high), len(fingertips)))
            model.geom_friction[fingertips, axis] = values
        # 固定种子时只改变指令不改变画面；每种颜色都有同样的位置分布。
        sampled = str(rng.choice(COLORS))
        target_color = base.target_color or sampled
        cube = replace(base.cube, size=base.cube.size + uniform(randomization.cube_size_offset))
        low, high = np.array(randomization.cube_position).T
        pairs = np.triu_indices(len(COLORS), k=1)
        for _ in range(1000):
            positions = rng.uniform(low, high, (len(COLORS), 2))
            if np.linalg.norm(positions[pairs[0]] - positions[pairs[1]], axis=1).min() >= 2 * cube.size:
                break
        else:
            raise ValueError("立方体区域不足，无法无重叠地摆放四个立方体")
        for name, xy in zip(COLORS, positions, strict=True):
            scene.draw_cube(model, name, cube, xy, uniform(randomization.cube_yaw))
        trash = replace(
            base.trash,
            position=tuple(uniform(span) for span in randomization.trash_position),
            inner=uniform(randomization.trash_size),
            color=shift_hue(base.trash.color, uniform(randomization.trash_hue)),
        )
        style = str(rng.choice(randomization.ground_style))
        robot_color = shift_hue(base.robot_color, uniform(randomization.robot_hue)) if base.robot_color else None
        scene.draw_scene(model, trash, style, robot_color)
        self._cube, self._trash = cube, trash
        self._select_target(target_color)

    @property
    def instruction(self) -> str:
        return f"{self.active_task.name}_{self.target_color}"

    def _termination_causes(self) -> dict[str, bool]:
        """此刻哪些结束条件成立。"""
        cube = self.data.xpos[self._target_body]
        forces = np.linalg.norm(self._contacts(self._collision_sensors), axis=-1)
        return {
            "success": self._inside_trash() and not self._pinched(),
            "cube_dropped": bool(cube[2] < FLOOR_HEIGHT),
            "ee_workspace_collision": bool(forces.max() > CONTACT_FORCE_LIMIT),
            "nan": not bool(np.isfinite(self.data.qpos).all()),
        }


JOINT_VEL_LIMIT = 2.0
JOINT_VEL_CURRICULUM = ((0, 0.01), (25_000, 0.1), (50_000, 1.0))


def motion_penalties(self) -> dict[str, float]:
    position = self.data.qpos[self._joint_qpos]
    velocity = self.data.qvel[self._joint_dof]
    terms = {
        # 相邻两步之间动作变化的平方和。
        "action_rate": -float(np.sum(np.square(self._action - self._previous_action))),
        # 关节超出行程的范围，按关节求和。
        "joint_pos_limits": -float(np.sum(np.maximum(self._limits[:, 0] - position, 0.0) + np.maximum(position - self._limits[:, 1], 0.0))),
        # 关节超出速度阈值的部分，按关节求和。
        "joint_vel_hinge": -float(np.sum(np.maximum(np.abs(velocity) - JOINT_VEL_LIMIT, 0.0))),
    }
    weight = next(w for step, w in reversed(JOINT_VEL_CURRICULUM) if self.iteration >= step)
    return {
        "action_rate": 0.01 * terms["action_rate"],
        "joint_pos_limits": 10.0 * terms["joint_pos_limits"],
        "joint_vel_hinge": weight * terms["joint_vel_hinge"],
    }


class ReachTask(Task, PickCubeEnv):
    name = "reach"
    prompt = "find the {color} cube with the wrist camera and point the gripper at it"
    REWARD_WEIGHTS = {"search": 0.25, "reach": 1.0}
    goal = ("reach", 0.8)
    penalties = motion_penalties

    def initial(self) -> None:
        self.data.qpos[self._joint_qpos] = self._home
        self.data.ctrl[self._actuators] = self._home
        mujoco.mj_forward(self.model, self.data)

    @staticmethod
    def rewards(env, diagnostics):
        visible = diagnostics["target_visible"]
        return {
            "search": (1 + diagnostics["camera_cos"]) / 4 + visible / 2,
            "reach": float(visible * np.exp(-((diagnostics["aim_error"] / env._cube.size) ** 2))),
        }


class GraspTask(Task, PickCubeEnv):
    name = "grasp"
    prompt = "approach the {color} cube, grasp it and lift it"
    REWARD_WEIGHTS = {"approach": 1.0, "grasp": 0.5, "lift": 1.0}
    goal = ("lift", 0.5)
    penalties = motion_penalties
    LIFT_HEIGHT = 0.03
    APPROACH_CURRICULUM = ((0.00, 0.10, 1.00), (0.50, 0.07, 0.70), (0.80, 0.05, 0.45))

    def initial(self) -> None:
        """钳口张开，目标方块在夹持点下方。"""
        pose = np.array([0.832, 0.064, 0.596, 0.434, -1.527, so101.GRIPPER_MID])
        self.data.qpos[self._joint_qpos] = self.data.ctrl[self._actuators] = pose
        mujoco.mj_forward(self.model, self.data)
        xy = self.data.site_xpos[self._grasp_site, :2]
        yaw = -pose[so101.ALL_JOINTS.index("shoulder_pan")]
        self.data.qpos[self._cube_qpos : self._cube_qpos + 7] = (*xy, self._cube.size / 2, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2))
        mujoco.mj_forward(self.model, self.data)

    @staticmethod
    def rewards(env, diagnostics):
        distance, angle = next((d, a) for fraction, d, a in reversed(GraspTask.APPROACH_CURRICULUM) if env.progress >= fraction)
        return {
            "approach": float(np.exp(-(diagnostics["pinch_distance"] ** 2) / distance**2 - (diagnostics["skew"] / angle) ** 2)),
            **GraspTask.holding(env),
        }

    @staticmethod
    def holding(env):
        grasp = float(env._pinched())
        height = max(0.0, env.data.xpos[env._target_body, 2] - env._cube.size / 2)
        return {"grasp": grasp, "lift": float(min(1.0, height / GraspTask.LIFT_HEIGHT) * grasp)}


class CarryTask(Task, PickCubeEnv):
    name = "carry"
    prompt = "carry the {color} cube over to the trash can"
    REWARD_WEIGHTS = {"grasp": 0.5, "lift": 1.0, "place": 1.0}
    goal = ("place", 0.5)
    penalties = motion_penalties
    PLACE_STD = 0.08

    def initial(self) -> None:
        """通过真实接触夹紧并抬起，不用焊接约束模拟抓取。"""
        GraspTask.initial(self)
        pose = self.data.qpos[self._joint_qpos].copy()
        for joint, target, steps in (("gripper", so101.GRIPPER_RANGE[0], 55), ("shoulder_lift", -0.25, 30)):
            pose[so101.ALL_JOINTS.index(joint)] = target
            self._move_to(pose, steps)

    @staticmethod
    def rewards(env, diagnostics):
        holding = GraspTask.holding(env)
        local = env._trash_rotation.T @ (env.data.xpos[env._target_body] - env.data.xpos[env._trash_body])
        clearance = local[2] - scene.trash_top(env.model) - env._cube.size / 2
        error = local[:2] @ local[:2] + clearance**2
        over_opening = clearance >= 0 and max(abs(local[:2])) < (scene.trash_width(env.model) - env._cube.size) / 2
        place = float(np.exp(-error / CarryTask.PLACE_STD**2) * holding["grasp"] * (1.0 if over_opening else 0.5))
        return {**holding, "place": place}


class ReleaseTask(Task, PickCubeEnv):
    name = "release"
    prompt = "drop the {color} cube into the trash can"
    REWARD_WEIGHTS = {"success": 10.0}
    goal = ("success", 0.5)
    penalties = motion_penalties

    def randomize_scene(self) -> None:
        super().randomize_scene()
        # 独立练习时把桶放到搬运轨迹的终点，远离地上的干扰方块。
        self._trash = replace(self._trash, position=(0.255, 0.164))
        start = scene.trash_qpos(self.model)
        self.model.qpos0[start : start + 2] = self._trash.position

    def initial(self) -> None:
        CarryTask.initial(self)
        pose = self.data.qpos[self._joint_qpos].copy()
        pose[so101.ALL_JOINTS.index("shoulder_pan")] = -0.65
        pose[so101.ALL_JOINTS.index(so101.GRIPPER_JOINT)] = so101.GRIPPER_RANGE[0]
        self._move_to(pose, 85)

    @staticmethod
    def rewards(env, diagnostics):
        return {"success": float(not env._pinched() and env._inside_trash())}


TASKS = (ReachTask, GraspTask, CarryTask, ReleaseTask)


REWARD_KEYS = tuple(dict.fromkeys(key for task in TASKS for key in task.REWARD_WEIGHTS)) + ("action_rate", "joint_pos_limits", "joint_vel_hinge")


def instructions() -> dict[str, str]:
    return {f"{task.name}_{color}": task.prompt.format(color=color) for task in TASKS for color in COLORS}


class Curriculum:
    """phase 是训练进度，active 是当前回合正在执行的任务。"""

    def __init__(self, steps: int, through: str | None, target_color: str | None):
        count = [task.name for task in TASKS].index(through) + 1 if through is not None else len(TASKS)
        self.tasks = TASKS[:count]
        self.phase = self.active = self.tasks[0]
        self.colors = {target_color} if target_color else set(COLORS)
        self.completed: set[str] = set()
        self.phase_steps = max(1, steps // count)
        self.elapsed = 0

    def reset_episode(self) -> None:
        self.active = self.tasks[0]

    def update(self, env, info: dict, terminated: bool) -> None:
        task = self.active
        info["training_stage"] = self.phase.name
        info["diagnostics"] = {f"active_{t.name}": float(task is t) for t in TASKS} | info["diagnostics"]
        self.advance(env.target_color, info["rewards"], terminated)
        info["phase_changed"] = self.phase.name != info["training_stage"]

    def advance(self, color: str, rewards: dict[str, float], terminated: bool) -> None:
        self.elapsed += 1
        if terminated or not self.active.reached(rewards):
            return
        if self.active is self.phase:
            self.completed.add(color)
            if self.phase is self.tasks[-1] or self.elapsed < self.phase_steps or self.completed != self.colors:
                return
            self.completed.clear()
            self.elapsed = 0
            self.phase = self.tasks[self.tasks.index(self.phase) + 1]
        self.active = self.tasks[self.tasks.index(self.active) + 1]


TASK_NAME = "pick_cube"  # 任务自己的名字：gym id 的后半段。

GYM_ID = f"gym_walkbaby/{TASK_NAME}"  # LeRobot 的工具靠这个 id 把这个环境建出来。


if GYM_ID not in gym.registry:
    gym.register(id=GYM_ID, entry_point=ReachTask)
