"""The base class every WalkBaby task derives from.

One task, one environment: a compiled model, one ``MjData``, one camera. The
base owns the model, the physics, the renderer and the episode bookkeeping; a
subclass supplies the scene, the randomization and the reward terms.
"""

from __future__ import annotations

import mujoco
import numpy as np

from walkbaby.scene import assemble
from walkbaby.scene import render as render_mod
from walkbaby.scene import so101


class TaskEnv:
    """One environment of one task.

    The step protocol is the same for every task:

    * ``reset()`` starts a fresh episode and returns the first observation.
    * ``step(action)`` advances one policy step and returns
      ``(obs, rewards, terminated, truncated, causes)``. An episode that ends
      is reset before the observation is taken, so the observation always
      describes a live episode; ``causes`` says which condition ended it, which
      is what a run log has to show to be readable.
    """

    def __init__(
        self,
        scene_config: assemble.SceneConfig,
        *,
        decimation: int,
        episode_length_s: float = 10.0,
        seed: int = 0,
        render: bool = True,
        play: bool = False,
    ):
        self.scene_config = scene_config
        self.play = play
        self.decimation = decimation
        self.rng = np.random.default_rng(seed)

        self.model = assemble.build_model(scene_config)
        self.data = mujoco.MjData(self.model)
        self.renderer = (
            render_mod.CameraRenderer(
                self.model, so101.name("wrist_cam"), *scene_config.image_size
            )
            if render
            else None
        )

        self.max_episode_steps = (
            1 << 30
            if play
            else round(episode_length_s / (decimation * assemble.PHYSICS_TIMESTEP))
        )
        self._action = np.zeros(self.action_dim)
        self._previous_action = np.zeros(self.action_dim)
        self._step_count = 0

    ##
    # Interface a task has to fill in.
    ##

    @property
    def action_dim(self) -> int:
        """How many numbers one action holds."""
        raise NotImplementedError

    @property
    def state_dims(self) -> dict[str, int]:
        """Flat observation sizes of the actor and the critic."""
        raise NotImplementedError

    def _reset_episode(self) -> None:
        """Put the environment into a fresh episode."""
        raise NotImplementedError

    def _apply_action(self, action: np.ndarray) -> None:
        """Write one action into the actuators."""
        raise NotImplementedError

    def _reward_terms(self) -> dict[str, float]:
        """The weighted reward terms of the current step."""
        raise NotImplementedError

    def _termination_causes(self) -> dict[str, bool]:
        """Which end conditions hold right now."""
        raise NotImplementedError

    def _actor_state(self) -> np.ndarray:
        """The actor's observation, without the camera."""
        raise NotImplementedError

    def _critic_state(self) -> np.ndarray:
        """The critic's observation, without the camera."""
        raise NotImplementedError

    ##
    # Stepping.
    ##

    def reset(self) -> dict[str, np.ndarray]:
        """Start a new episode and return its first observation."""
        self._reset_episode()
        self._step_count = 0
        return self._observe()

    def step(
        self, action: np.ndarray
    ) -> tuple[
        dict[str, np.ndarray],
        dict[str, float],
        bool,
        bool,
        dict[str, bool],
    ]:
        """Advance one policy step."""
        self._previous_action[:] = self._action
        self._action[:] = action
        self._apply_action(action)
        self._advance()
        self._step_count += 1

        rewards = self._reward_terms()
        causes = self._termination_causes()
        terminated = any(causes.values())
        truncated = self._step_count >= self.max_episode_steps
        if terminated or truncated:
            self._reset_episode()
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
        return None

    ##
    # Observations.
    ##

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
        height, width = self.scene_config.image_size
        return height, width, 3

    def close(self) -> None:
        if self.renderer is not None:
            self.renderer.close()
