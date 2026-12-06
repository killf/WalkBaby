"""Pick the target cube off the table and put it into the box beside it.

The target is told apart from the three distractors by colour, so a state-only
policy cannot solve the task: the wrist camera is load-bearing. The actor sees
the image and the arm's own state; only the critic is told where the cube is.

Everything runs in NumPy on the CPU. The physics is MuJoCo's own thread pool
and the network lives on the GPU, so the environment hands out NumPy arrays and
the runner moves them.
"""

from __future__ import annotations

import re

import mujoco
import numpy as np

from walkbaby.robot import so101_constants as so101
from walkbaby.robot import workspace as ws
from walkbaby.sim import render as render_mod
from walkbaby.sim import scene
from walkbaby.sim.batch import SimBatch
from walkbaby.tasks import mdp

##
# Tuned constants.
##

IMAGE_HEIGHT = 128
IMAGE_WIDTH = 96
"""Wrist camera render size, 3:4 to match the real wrist camera (480x640)."""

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

CUBE_POSE_RANGE = {"x": (-0.03, 0.03), "y": (-0.03, 0.03), "yaw": (-0.35, 0.35)}
DISTRACTOR_POSE_RANGE = {"x": (-0.04, 0.04), "y": (-0.04, 0.04), "yaw": (-3.14, 3.14)}

JOINT_POS_NOISE = 0.01
JOINT_VEL_NOISE = 1.5
"""Uniform observation noise on the actor's proprioception, in rad and rad/s."""

CONTACT_FORCE_LIMIT = 10.0
"""Newtons of gripper-on-table force that end an episode."""

FLOOR_HEIGHT = -0.05
"""How far below the table surface the cube counts as dropped."""

GOAL_POS = np.array([
    ws.BOX_CENTER[0],
    ws.BOX_CENTER[1],
    ws.TABLE_HEIGHT + ws.BOX_FLOOR + ws.CUBE_SIZE / 2.0,
])
"""Where the cube rests once it is inside the box."""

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
"""Slide, spin and roll friction of the fingertip geoms, drawn once per
environment."""


class PickCubeEnv:
    """A batch of pick-cube environments on one MuJoCo model."""

    def __init__(
        self,
        num_envs: int,
        *,
        seed: int = 0,
        num_threads: int = 0,
        render: bool = True,
        play: bool = False,
    ):
        self.num_envs = num_envs
        self.play = play
        self.rng = np.random.default_rng(seed)

        self.model = scene.compile_scene()
        self.batch = SimBatch(self.model, num_envs, num_threads)
        self.renderer = (
            render_mod.CameraRenderer(
                self.model, so101.name("wrist_cam"), IMAGE_HEIGHT, IMAGE_WIDTH
            )
            if render
            else None
        )

        joints = tuple(so101.name(j) for j in so101.ALL_JOINTS)
        self._joint_qpos = np.array([self.batch.qpos_address(j) for j in joints])
        self._joint_dof = np.array([self.batch.dof_address(j) for j in joints])
        self._actuators = self.batch.actuator_ids(joints)
        self._lower = self.model.jnt_range[
            [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in joints], 0
        ]
        self._upper = self.model.jnt_range[
            [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in joints], 1
        ]
        self._home = np.array([so101.HOME_JOINT_POS[j] for j in so101.ALL_JOINTS])
        self._cube_qpos = {
            cube: self.batch.qpos_address(f"{cube}/cube_joint") for cube in ws.ALL_CUBES
        }
        self._grasp_sensors = self._sensor_names(scene.GRASP_SENSOR_PREFIX)
        self._collision_sensors = self._sensor_names(scene.COLLISION_SENSOR_PREFIX)
        self._fingertips = self._fingertip_geoms()

        self.max_episode_steps = (
            1 << 30 if play else round(EPISODE_LENGTH_S / (DECIMATION * scene.PHYSICS_TIMESTEP))
        )
        self.joint_vel_weight = REWARD_WEIGHTS["joint_vel_hinge"]

        self._actions = np.zeros((num_envs, len(so101.ALL_JOINTS)))
        self._previous_actions = np.zeros_like(self._actions)
        self._steps = np.zeros(num_envs, dtype=np.int64)
        self._images = np.zeros((num_envs, IMAGE_HEIGHT, IMAGE_WIDTH, 3), dtype=np.uint8)

        self._randomize_fingertip_friction()
        self.reset()

    ##
    # Model lookups.
    ##

    def _sensor_names(self, prefix: str) -> tuple[str, ...]:
        names = [
            mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_SENSOR, i)
            for i in range(self.model.nsensor)
        ]
        return tuple(n for n in names if n is not None and n.startswith(prefix))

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
    # Domain randomization.
    ##

    def _randomize_fingertip_friction(self) -> None:
        """Draw each environment's fingertip friction once, as absolute values.

        The batch applies the expanded field before every call, so writing an
        absolute value can never accumulate across resets.
        """
        friction = self.batch.expand("geom_friction")
        count = (self.num_envs, len(self._fingertips))
        for axis, (kind, low, high) in FINGERTIP_FRICTION_RANGES.items():
            if kind == "uniform":
                friction[:, self._fingertips, axis] = self.rng.uniform(low, high, count)
            else:
                friction[:, self._fingertips, axis] = np.exp(
                    self.rng.uniform(np.log(low), np.log(high), count)
                )

    ##
    # Episode control.
    ##

    def set_iteration(self, iteration: int) -> None:
        """Advance the reward curriculum to a training iteration."""
        if self.play:
            return
        weight = JOINT_VEL_CURRICULUM[0][1]
        for step, candidate in JOINT_VEL_CURRICULUM:
            if iteration >= step:
                weight = candidate
        self.joint_vel_weight = weight

    def reset(self) -> dict[str, np.ndarray]:
        """Reset every environment and return the first observation."""
        self._reset_envs(np.arange(self.num_envs))
        return self._observe()

    def _reset_envs(self, ids: np.ndarray) -> None:
        qpos = self.batch.qpos[ids].copy()
        qpos[:, self._joint_qpos] = self._home
        for cube, address in self._cube_qpos.items():
            ranges = CUBE_POSE_RANGE if cube == ws.TARGET_CUBE else DISTRACTOR_POSE_RANGE
            count = len(ids)
            spawn = ws.cube_spawn_pos(cube)
            yaw = self.rng.uniform(*ranges["yaw"], count)
            qpos[:, address : address + 3] = (
                spawn
                + np.stack([
                    self.rng.uniform(*ranges["x"], count),
                    self.rng.uniform(*ranges["y"], count),
                    np.zeros(count),
                ], axis=-1)
            )
            qpos[:, address + 3 : address + 7] = np.stack(
                [np.cos(yaw / 2.0), np.zeros(count), np.zeros(count), np.sin(yaw / 2.0)],
                axis=-1,
            )
        self.batch.qpos[ids] = qpos
        self.batch.qvel[ids] = 0.0
        self.batch.ctrl[np.ix_(ids, self._actuators)] = self._home
        self.batch.time[ids] = 0.0
        self.batch.forward(ids=ids)
        self._actions[ids] = 0.0
        self._previous_actions[ids] = 0.0
        self._steps[ids] = 0

    ##
    # Stepping.
    ##

    def step(
        self, actions: np.ndarray
    ) -> tuple[
        dict[str, np.ndarray],
        dict[str, np.ndarray],
        np.ndarray,
        np.ndarray,
        dict[str, np.ndarray],
    ]:
        """Advance one policy step.

        Returns ``(obs, rewards, terminated, truncated, causes)``. Environments
        that ended are reset before the observation is taken, so the observation
        always describes a live episode; ``causes`` says which condition ended
        each one, which is what a run log has to show to be readable.
        """
        self._previous_actions[:] = self._actions
        self._actions[:] = actions
        self.batch.ctrl[:, self._actuators] = self._home + ACTION_SCALE * actions
        self.batch.step(nstep=DECIMATION)
        self._steps += 1

        rewards, causes = self._rewards_and_terminations()
        terminated = np.zeros(self.num_envs, dtype=bool)
        for condition in causes.values():
            terminated |= condition
        truncated = self._steps >= self.max_episode_steps
        done = np.nonzero(terminated | truncated)[0]
        if done.size:
            self._reset_envs(done)
        return self._observe(), rewards, terminated, truncated, causes

    def _grasp(self) -> np.ndarray:
        found = np.concatenate(
            [self.batch.sensor(name).data for name in self._grasp_sensors], axis=1
        )
        return mdp.grasp_reward(found > 0)

    def _rewards_and_terminations(self) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        qpos = self.batch.qpos
        qvel = self.batch.qvel
        cube = self.batch.body_xpos(ws.cube_body_name(ws.TARGET_CUBE))
        site = self.batch.site_xpos(so101.name(so101.GRASP_SITE))
        grasp = self._grasp()
        inside = mdp.in_box(
            cube, ws.BOX_CENTER, ws.BOX_INNER / 2.0, ws.BOX_TOP, ws.TABLE_HEIGHT
        )
        force = np.stack(
            [self.batch.sensor(name).data for name in self._collision_sensors], axis=1
        )

        terms = {
            "reach": mdp.reach_reward(site, cube, REACH_STD),
            "grasp": grasp,
            "lift": mdp.lift_reward(cube[:, 2] - ws.TABLE_HEIGHT, grasp, LIFT_STD),
            "place": mdp.place_reward(cube, GOAL_POS, grasp, PLACE_STD),
            "success": mdp.success_reward(inside),
            "action_rate": mdp.action_rate_cost(self._actions, self._previous_actions),
            "joint_pos_limits": mdp.joint_pos_limit_cost(
                qpos, self._joint_qpos, self._lower, self._upper
            ),
            "joint_vel_hinge": mdp.joint_velocity_hinge_cost(
                qvel, self._joint_dof, JOINT_VEL_LIMIT
            ),
        }
        weights = dict(REWARD_WEIGHTS)
        weights["joint_vel_hinge"] = self.joint_vel_weight
        rewards = {name: weights[name] * value for name, value in terms.items()}

        causes = {
            "success": inside,
            "cube_dropped": mdp.cube_dropped(cube, ws.TABLE_HEIGHT, FLOOR_HEIGHT),
            "ee_workspace_collision": mdp.illegal_contact(force, CONTACT_FORCE_LIMIT),
            "nan": mdp.nan_detected(qpos),
        }
        return rewards, causes

    ##
    # Observations.
    ##

    def _observe(self) -> dict[str, np.ndarray]:
        position = mdp.joint_pos_rel(self.batch.qpos, self._joint_qpos, self._home)
        velocity = mdp.joint_vel(self.batch.qvel, self._joint_dof)
        cube = self.batch.body_xpos(ws.cube_body_name(ws.TARGET_CUBE))

        if self.play:
            noisy_position, noisy_velocity = position, velocity
        else:
            noisy_position = position + self.rng.uniform(
                -JOINT_POS_NOISE, JOINT_POS_NOISE, position.shape
            )
            noisy_velocity = velocity + self.rng.uniform(
                -JOINT_VEL_NOISE, JOINT_VEL_NOISE, velocity.shape
            )

        observation = {
            "actor": np.concatenate(
                [noisy_position, noisy_velocity, self._actions], axis=1
            ).astype(np.float32),
            # The actor never sees the cube pose; only the critic does.
            "critic": np.concatenate(
                [position, velocity, self._actions, cube - np.array(so101.ARM_BASE_POS)],
                axis=1,
            ).astype(np.float32),
        }
        if self.renderer is not None:
            self.renderer.render(self.batch.qpos, self._images)
            observation["camera"] = self._images
        return observation

    @property
    def action_dim(self) -> int:
        return len(so101.ALL_JOINTS)

    @property
    def state_dims(self) -> dict[str, int]:
        """Flat observation sizes of the actor and the critic."""
        return {
            "actor": 3 * len(so101.ALL_JOINTS),
            "critic": 3 * len(so101.ALL_JOINTS) + 3,
        }

    @property
    def image_shape(self) -> tuple[int, int, int]:
        """``(height, width, channels)`` of the camera observation."""
        return (IMAGE_HEIGHT, IMAGE_WIDTH, 3)

    def close(self) -> None:
        if self.renderer is not None:
            self.renderer.close()
