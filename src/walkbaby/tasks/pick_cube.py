"""Pick the cube off the floor and put it into the trash can beside it.

There is one cube and one trash can. The cube's colour and position are drawn
with the scene, so a state-only policy cannot solve the task: the wrist camera is
load-bearing. The actor sees the image and the arm's own state; only the critic
is told where the cube is.

Everything runs in NumPy on the CPU. The physics is one MuJoCo simulation and
the network lives on the GPU, so the environment hands out NumPy arrays and the
runner moves them.

The scene is described by :class:`PickCubeConfig`: the floor, the trash can, the
cube and the arm's colour, plus the ranges the scene may drift over. The
randomization lives here, in the environment, and is written into the compiled
model in place.

A scene is drawn once, when the environment is created, and :meth:`PickCubeEnv.randomize_scene`
draws another one on demand. A reset never draws: it restores the initial state
of the scene that is already in the model, so the same scene can be replayed
episode after episode. A step never resets either: the caller decides when the
episode ends and calls :meth:`PickCubeEnv.reset` itself.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from dataclasses import field
from dataclasses import replace

import mujoco
import numpy as np

from walkbaby.scene import assemble
from walkbaby.scene import ground
from walkbaby.scene import render as render_mod
from walkbaby.scene import so101
from walkbaby.scene import trash
from walkbaby.scene.assemble import CubeSpec
from walkbaby.scene.assemble import RandomizationConfig
from walkbaby.scene.assemble import SceneConfig

##
# Tuned constants.
##

DECIMATION = 8
"""(1/240) s x 8 = 1/30 s per policy step, i.e. exactly 30 Hz. This matches
LeRobot's environments and the real driver's 30 Hz ceiling, so no resampling is
needed. The model's own option is 0.005 s (200 Hz); 240 Hz keeps the step finer
than the one the grasp was validated at."""

EPISODE_LENGTH_S = 10.0

ACTION_SCALE = 0.5
"""Radians of joint travel per unit action, applied around the HOME pose."""

REACH_STD = 0.10
LIFT_STD = 0.05
PLACE_STD = 0.08
JOINT_VEL_LIMIT = 2.0
"""Hinge limit for the joint-velocity penalty, rad/s. The STS3215's own ceiling
is about 5.1 rad/s; the template's 0.5 rad/s would tax the reaching motion this
task needs."""

CONTACT_FORCE_LIMIT = 10.0
"""Newtons of gripper-on-floor force that end an episode."""

FLOOR_HEIGHT = -0.05
"""How far below the floor the cube counts as dropped."""

JOINT_POS_NOISE = 0.01
JOINT_VEL_NOISE = 1.5
"""Uniform observation noise on the actor's proprioception, in rad and rad/s."""

CUBE_HUE_RANGE = (0.0, 360.0)
"""The cube's hue is drawn from the whole circle whenever the scene is drawn,
whatever the domain randomization says, so the policy cannot lean on one
colour."""

CUBE_POSITION_RANGE = ((0.13, 0.22), (-0.16, -0.03))
"""The box the cube's centre is drawn from whenever the scene is drawn, in
metres, as ``((x_min, x_max), (y_min, y_max))`` in the arm's frame. Every
corner is reachable at pinch height without the arm touching the floor."""

CUBE_YAW_RANGE = (-0.35, 0.35)
"""The cube's heading, in radians, drawn whenever the scene is drawn."""

TRASH_POSITION_RANGE = ((0.15, 0.23), (0.05, 0.15))
"""The box the trash can's centre is drawn from whenever the scene is drawn, in
metres. Its y range starts beyond the cube's, so the two can never spawn into
each other."""

REWARD_WEIGHTS: dict[str, float] = {
    "reach": 1.0,
    "grasp": 0.5,
    "lift": 1.0,
    "place": 1.0,
    "success": 10.0,
    "action_rate": 0.01,
    "joint_pos_limits": 10.0,
    "joint_vel_hinge": 0.01,
}
"""Every weight is positive. The penalties return <= 0, so their weighted value
is <= 0 by construction: on every run each logged penalty column must be <= 0."""

JOINT_VEL_CURRICULUM: tuple[tuple[int, float], ...] = (
    (0, 0.01),
    (500, 0.1),
    (1000, 1.0),
)
"""``(iteration, weight)`` stages for the joint-velocity penalty. It is
introduced after skill discovery: at full weight from the start it blocks the
reaching motion the task needs."""

FINGERTIP_FRICTION_RANGES = {
    0: ("uniform", 0.3, 1.5),
    1: ("log_uniform", 1e-4, 2e-2),
    2: ("log_uniform", 1e-5, 5e-3),
}
"""Slide, spin and roll friction of the fingertip geoms."""

DOMAIN_RANDOMIZATION = RandomizationConfig(
    cube_size=(0.0299, 0.0301),
    trash_size=(0.085, 0.095),
    trash_hue=(-10.0, 10.0),
    ground_style=ground.STYLES,
    robot_hue=(-10.0, 10.0),
)
"""The domain randomization of docs/task-design/pick-cube.md section 9: the cube
is 30 mm +-0.1 mm and the hues jitter by ten degrees. A run opts in with
``train --dr``; without it every range stays ``None``."""


@dataclass(frozen=True)
class PickCubeConfig:
    """The pick-cube task: the scene, the randomization and the control rate."""

    scene: SceneConfig = field(default_factory=SceneConfig)
    randomization: RandomizationConfig = field(default_factory=RandomizationConfig)
    decimation: int = DECIMATION
    episode_length_s: float = EPISODE_LENGTH_S


class PickCubeEnv:
    """One pick-cube environment: an arm, one cube and a trash can.

    It owns the compiled model, the physics, the wrist camera and the episode
    bookkeeping, and it holds the task's own rewards, terminations and
    randomization as methods.

    The step protocol: ``reset()`` starts a fresh episode and returns its first
    observation; ``step(action)`` advances one policy step and returns
    ``(obs, rewards, terminated, truncated, causes)``. ``causes`` says which
    condition ended the episode, if any.

    A step never resets. When an episode ends the environment stays where it
    ended, and the caller calls ``reset()`` to start the next one — that is the
    only way the state is restored. ``reset()`` restores the initial state of
    the scene that is already in the model; it never draws a new one.
    ``randomize_scene()`` draws a new scene and writes it into the model, and it
    is called once when the environment is created.

    ``step(action)`` commands the arm; ``step_idle()`` advances the physics
    without commanding anything, which is what a viewer steps through.
    """

    def __init__(
        self,
        config: PickCubeConfig | None = None,
        *,
        seed: int = 0,
        render: bool = True,
        play: bool = False,
    ):
        self.config = config if config is not None else PickCubeConfig()
        self.play = play
        self.decimation = self.config.decimation
        self.rng = np.random.default_rng(seed)

        self.model = assemble.build_model(self.config.scene)
        self.data = mujoco.MjData(self.model)
        self.renderer = (
            render_mod.CameraRenderer(
                self.model, so101.name("wrist_cam"), *self.config.scene.image_size
            )
            if render
            else None
        )
        self.max_episode_steps = (
            1 << 30
            if play
            else round(
                self.config.episode_length_s / (self.decimation * assemble.PHYSICS_TIMESTEP)
            )
        )
        self._action = np.zeros(self.action_dim)
        self._previous_action = np.zeros(self.action_dim)
        self._step_count = 0

        joints = tuple(so101.name(joint) for joint in so101.ALL_JOINTS)
        self._joint_qpos, self._joint_dof = self._joint_addresses(joints)
        joint_ids = self._joint_ids(joints)
        self._lower = self.model.jnt_range[joint_ids, 0]
        self._upper = self.model.jnt_range[joint_ids, 1]
        self._actuators = np.array(
            [
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, joint)
                for joint in joints
            ]
        )
        self._home = np.array([so101.HOME_JOINT_POS[joint] for joint in so101.ALL_JOINTS])

        self._cube_qpos = self._cube_address(self.config.scene.cube.name)
        self._target_body = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, self.config.scene.cube_body()
        )
        self._grasp_site = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_SITE, so101.name(so101.GRASP_SITE)
        )
        self._grasp_sensors = self._sensor_names(assemble.GRASP_SENSOR_PREFIX)
        self._collision_sensors = self._sensor_names(assemble.COLLISION_SENSOR_PREFIX)
        self._fingertips = self._fingertip_geoms()

        self.joint_vel_weight = REWARD_WEIGHTS["joint_vel_hinge"]
        self._cube: CubeSpec = self.config.scene.cube
        self._trash = self.config.scene.trash
        self._ground_style = self.config.scene.ground_style
        self._cube_yaw: float = 0.0

        self._randomize_fingertip_friction()
        self.randomize_scene()
        self.reset()

    ##
    # Model lookups.
    ##

    def _joint_ids(self, joints: tuple[str, ...]) -> np.ndarray:
        ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, joint) for joint in joints
        ]
        assert all(i >= 0 for i in ids), f"missing joints in {joints}"
        return np.array(ids)

    def _joint_addresses(self, joints: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
        ids = self._joint_ids(joints)
        return np.array(self.model.jnt_qposadr[ids]), np.array(self.model.jnt_dofadr[ids])

    def _cube_address(self, cube: str) -> int:
        joint = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{cube}/{assemble.CUBE_JOINT}"
        )
        assert joint >= 0, f"no cube named {cube!r} in the scene"
        return int(self.model.jnt_qposadr[joint])

    def _sensor_names(self, prefix: str) -> tuple[str, ...]:
        names = [
            mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_SENSOR, i)
            for i in range(self.model.nsensor)
        ]
        return tuple(n for n in names if n is not None and n.startswith(prefix))

    def _sensor_data(self, name: str) -> np.ndarray:
        sensor = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SENSOR, name)
        assert sensor >= 0, f"no sensor named {name!r} in the scene"
        start = int(self.model.sensor_adr[sensor])
        return self.data.sensordata[start : start + int(self.model.sensor_dim[sensor])]

    def _fingertip_geoms(self) -> np.ndarray:
        pattern = re.compile(so101.FINGERTIP_GEOMS)
        ids = []
        for geom in range(self.model.ngeom):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, geom) or ""
            if pattern.fullmatch(name.rsplit("/", 1)[-1]):
                ids.append(geom)
        assert ids, f"no geom matches {so101.FINGERTIP_GEOMS!r}"
        return np.array(ids, dtype=np.intp)

    ##
    # Randomization.
    ##

    def _randomize_fingertip_friction(self) -> None:
        """Draw the fingertip friction once, as absolute values.

        The friction is written as an absolute value, so it cannot accumulate
        across resets.
        """
        for axis, (kind, low, high) in FINGERTIP_FRICTION_RANGES.items():
            if kind == "uniform":
                values = self.rng.uniform(low, high, len(self._fingertips))
            else:
                values = np.exp(
                    self.rng.uniform(np.log(low), np.log(high), len(self._fingertips))
                )
            self.model.geom_friction[self._fingertips, axis] = values

    def randomize_scene(self) -> None:
        """Draw the scene and write it into the model.

        This is the only place the scene changes. It runs once when the
        environment is created, and the training loop calls it again at an
        episode boundary when it wants a new scene.

        Every write is absolute, so a redraw can never accumulate on top of the
        previous one.

        The state is left alone: the scene's geometry and colours are in the
        model, the cube's pose is in the state, so ``reset()`` has to follow
        this to put the cube where the new scene put it.
        """
        base = self.config.scene
        randomization = self.config.randomization

        self._cube = replace(
            base.cube,
            position=(
                float(self.rng.uniform(*CUBE_POSITION_RANGE[0])),
                float(self.rng.uniform(*CUBE_POSITION_RANGE[1])),
            ),
            size=self._uniform(randomization.cube_size, base.cube.size),
            color=assemble.shift_hue(base.cube.color, float(self.rng.uniform(*CUBE_HUE_RANGE))),
        )
        self._cube_yaw = float(self.rng.uniform(*CUBE_YAW_RANGE))
        assemble.set_cube_size(self.model, self._cube)
        assemble.set_cube_color(self.model, self._cube)

        self._trash = replace(
            base.trash,
            position=(
                float(self.rng.uniform(*TRASH_POSITION_RANGE[0])),
                float(self.rng.uniform(*TRASH_POSITION_RANGE[1])),
            ),
            inner=self._uniform(randomization.trash_size, base.trash.inner),
            color=assemble.shift_hue(
                base.trash.color, self._uniform(randomization.trash_hue, 0.0)
            ),
        )
        trash.set_geometry(self.model, self._trash)
        trash.set_position(self.model, self._trash)

        style = base.ground_style
        if randomization.ground_style:
            style = str(self.rng.choice(randomization.ground_style))
        self._ground_style = style
        ground.set_style(self.model, style)

        if base.robot_color is not None:
            assemble.set_robot_color(
                self.model,
                assemble.shift_hue(base.robot_color, self._uniform(randomization.robot_hue, 0.0)),
            )

    def _uniform(self, span: tuple[float, float] | None, default: float) -> float:
        """Draw from a range, or keep the nominal value."""
        if span is None:
            return default
        return float(self.rng.uniform(span[0], span[1]))

    ##
    # Episode control.
    ##

    def reset(self) -> dict[str, np.ndarray]:
        """Start a new episode and return its first observation.

        The scene stays as it is: only the state of the arm and the cube is
        restored, so every episode starts from the same picture. This is the
        only way the state is restored — ``step()`` never resets.
        """
        self._reset_episode()
        self._step_count = 0
        return self._observe()

    def step(
        self, action: np.ndarray
    ) -> tuple[dict[str, np.ndarray], dict[str, float], bool, bool, dict[str, bool]]:
        """Advance one policy step under the given action."""
        self._previous_action[:] = self._action
        self._action[:] = action
        self._apply_action(action)
        return self._finish_step()

    def step_idle(
        self,
    ) -> tuple[dict[str, np.ndarray], dict[str, float], bool, bool, dict[str, bool]]:
        """Advance one policy step without commanding the arm.

        The actuators keep the control they were last given, so the arm holds
        its pose. This is what a viewer needs: the physics has to move on, but
        there is no policy to draw an action from.

        The episode bookkeeping is the same as ``step()``: the rewards, the
        terminations and the step count all advance, and nothing is reset.
        """
        return self._finish_step()

    def _finish_step(
        self,
    ) -> tuple[dict[str, np.ndarray], dict[str, float], bool, bool, dict[str, bool]]:
        """Move the physics on and report what the step did."""
        self._advance()
        self._step_count += 1

        rewards = self._reward_terms()
        causes = self._termination_causes()
        terminated = any(causes.values())
        truncated = self._step_count >= self.max_episode_steps
        return self._observe(), rewards, terminated, truncated, causes

    def _advance(self) -> None:
        """Advance the physics by one policy step.

        ``mj_forward`` runs after the last substep so the contact sensors read
        the state the arm is actually in.
        """
        mujoco.mj_step(self.model, self.data, nstep=self.decimation)
        mujoco.mj_forward(self.model, self.data)

    def set_iteration(self, iteration: int) -> None:
        """Advance the reward curriculum to a training iteration."""
        if self.play:
            return
        weight = JOINT_VEL_CURRICULUM[0][1]
        for step, candidate in JOINT_VEL_CURRICULUM:
            if iteration >= step:
                weight = candidate
        self.joint_vel_weight = weight

    def _reset_episode(self) -> None:
        """Put the arm back at the HOME pose and the cube back where it started."""
        qpos = self.data.qpos
        qpos[self._joint_qpos] = self._home
        spec = self._cube
        yaw = self._cube_yaw
        qpos[self._cube_qpos : self._cube_qpos + 3] = (
            spec.position[0],
            spec.position[1],
            spec.size / 2.0,
        )
        qpos[self._cube_qpos + 3 : self._cube_qpos + 7] = [
            np.cos(yaw / 2.0),
            0.0,
            0.0,
            np.sin(yaw / 2.0),
        ]
        self.data.qvel[:] = 0.0
        self.data.ctrl[self._actuators] = self._home
        self.data.time = 0.0
        mujoco.mj_forward(self.model, self.data)
        self._action[:] = 0.0
        self._previous_action[:] = 0.0

    ##
    # Stepping.
    ##

    def _apply_action(self, action: np.ndarray) -> None:
        """The action is joint travel around the HOME pose."""
        self.data.ctrl[self._actuators] = self._home + ACTION_SCALE * action

    def _grasp_found(self) -> np.ndarray:
        """One flag per contact sensor: does it see the target cube?"""
        return np.concatenate([self._sensor_data(name) for name in self._grasp_sensors]) > 0

    def _collision_forces(self) -> np.ndarray:
        """One contact force vector per sensor."""
        return np.stack([self._sensor_data(name) for name in self._collision_sensors])

    @property
    def _target_size(self) -> float:
        return self._cube.size

    @property
    def _goal(self) -> np.ndarray:
        """Where the cube rests once it is inside the trash can."""
        return np.array([
            self._trash.position[0],
            self._trash.position[1],
            self._trash.floor_thickness + self._target_size / 2.0,
        ])

    ##
    # Rewards. Every term returns >= 0, every penalty <= 0.
    ##

    def _reach_reward(self) -> float:
        """Gaussian kernel on the distance from the grasp site to the cube."""
        site = self.data.site_xpos[self._grasp_site]
        cube = self.data.xpos[self._target_body]
        error = float(np.sum(np.square(cube - site)))
        return float(np.exp(-error / REACH_STD**2))

    def _grasp_reward(self) -> float:
        """1.0 while the gripper touches the target cube."""
        return float(np.any(self._grasp_found()))

    def _lift_reward(self, grasp: float) -> float:
        """Gaussian on the cube's height above the floor, gated on the grasp.

        Without the gate the policy is paid for pushing the cube along the
        floor, which is not a lift.
        """
        height = float(self.data.xpos[self._target_body][2])
        return float(np.exp(-np.square(height) / LIFT_STD**2) * grasp)

    def _place_reward(self, grasp: float) -> float:
        """Gaussian on the cube's distance to the goal point, gated on the grasp."""
        cube = self.data.xpos[self._target_body]
        error = float(np.sum(np.square(cube - self._goal)))
        return float(np.exp(-error / PLACE_STD**2) * grasp)

    def _success_reward(self) -> float:
        """1.0 while the cube counts as inside the trash can."""
        return 1.0 if self._inside_trash() else 0.0

    def _action_rate_cost(self) -> float:
        """Squared change of the action between two policy steps."""
        return -float(np.sum(np.square(self._action - self._previous_action)))

    def _joint_pos_limit_cost(self) -> float:
        """How far the joints are past their range, summed over joints."""
        position = self.data.qpos[self._joint_qpos]
        below = np.maximum(self._lower - position, 0.0)
        above = np.maximum(position - self._upper, 0.0)
        return -float(np.sum(below + above))

    def _joint_velocity_hinge_cost(self) -> float:
        """How far the joints exceed the velocity limit, summed over joints."""
        velocity = self.data.qvel[self._joint_dof]
        excess = np.maximum(np.abs(velocity) - JOINT_VEL_LIMIT, 0.0)
        return -float(np.sum(excess))

    def _reward_terms(self) -> dict[str, float]:
        """The weighted reward terms of the current step."""
        grasp = self._grasp_reward()
        terms = {
            "reach": self._reach_reward(),
            "grasp": grasp,
            "lift": self._lift_reward(grasp),
            "place": self._place_reward(grasp),
            "success": self._success_reward(),
            "action_rate": self._action_rate_cost(),
            "joint_pos_limits": self._joint_pos_limit_cost(),
            "joint_vel_hinge": self._joint_velocity_hinge_cost(),
        }
        return {
            name: value
            * (self.joint_vel_weight if name == "joint_vel_hinge" else REWARD_WEIGHTS[name])
            for name, value in terms.items()
        }

    ##
    # Terminations.
    ##

    def _inside_trash(self) -> bool:
        """True when the cube rests inside the trash can.

        The cube's centre must be within the trash can's clear width at its height
        and below the rim's top edge.
        """
        cube = self.data.xpos[self._target_body]
        height = cube[2] - self._trash.floor_thickness
        half = trash.half_width_at(self._trash, height)
        offset_x = cube[0] - self._trash.position[0]
        offset_y = cube[1] - self._trash.position[1]
        if self._trash.design == "round_trash":
            inside_xy = bool(np.hypot(offset_x, offset_y) < half)
        else:
            inside_xy = (abs(offset_x) < half) and (abs(offset_y) < half)
        return bool(inside_xy and cube[2] < self._trash.top)

    def _cube_dropped(self) -> bool:
        """True when the cube has fallen through the floor surface."""
        cube = self.data.xpos[self._target_body]
        return bool(cube[2] < FLOOR_HEIGHT)

    def _ee_workspace_collision(self) -> bool:
        """True when the gripper presses on the workspace too hard."""
        magnitude = np.linalg.norm(self._collision_forces(), axis=-1)
        return bool(magnitude.max() > CONTACT_FORCE_LIMIT)

    def _nan(self) -> bool:
        """True when the simulation has gone non-finite."""
        return not bool(np.isfinite(self.data.qpos).all())

    def _termination_causes(self) -> dict[str, bool]:
        """Which end conditions hold right now."""
        return {
            "success": self._inside_trash(),
            "cube_dropped": self._cube_dropped(),
            "ee_workspace_collision": self._ee_workspace_collision(),
            "nan": self._nan(),
        }

    ##
    # Observations.
    ##

    def _joint_positions(self) -> np.ndarray:
        """Joint positions relative to the HOME pose."""
        return self.data.qpos[self._joint_qpos] - self._home

    def _joint_velocities(self) -> np.ndarray:
        """Joint velocities."""
        return self.data.qvel[self._joint_dof]

    def _actor_state(self) -> np.ndarray:
        position = self._joint_positions()
        velocity = self._joint_velocities()
        if self.play:
            noisy_position, noisy_velocity = position, velocity
        else:
            noisy_position = position + self.rng.uniform(
                -JOINT_POS_NOISE, JOINT_POS_NOISE, position.shape
            )
            noisy_velocity = velocity + self.rng.uniform(
                -JOINT_VEL_NOISE, JOINT_VEL_NOISE, velocity.shape
            )
        return np.concatenate([noisy_position, noisy_velocity, self._action])

    def _critic_state(self) -> np.ndarray:
        cube = self.data.xpos[self._target_body]
        return np.concatenate(
            [
                self._joint_positions(),
                self._joint_velocities(),
                self._action,
                cube,
            ]
        )

    @property
    def action_dim(self) -> int:
        return len(so101.ALL_JOINTS)

    @property
    def state_dims(self) -> dict[str, int]:
        """Flat observation sizes of the actor and the critic."""
        joints = len(so101.ALL_JOINTS)
        return {
            "actor": 3 * joints,
            "critic": 3 * joints + 3,
        }

    def _observe(self) -> dict[str, np.ndarray]:
        observation = {
            "actor": self._actor_state().astype(np.float32),
            "critic": self._critic_state().astype(np.float32),
        }
        if self.renderer is not None:
            observation["camera"] = self.renderer.render(self.data.qpos)
        return observation

    @property
    def image_shape(self) -> tuple[int, int, int]:
        """``(height, width, channels)`` of the camera observation."""
        height, width = self.config.scene.image_size
        return height, width, 3

    def close(self) -> None:
        if self.renderer is not None:
            self.renderer.close()
