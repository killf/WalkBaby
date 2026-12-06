"""Thin wrapper over ``mujoco.batch`` for the training environments.

The batch runs every simulation on a thread pool and exposes the fields as rows
of NumPy arrays, so this module only adds name resolution (nothing is ever
addressed by a hard-coded index) and the few calls the environments need.

Memory scales with the number of threads, not the number of simulations, which
is what makes thousands of environments possible: one compiled model of this
scene is about 60 MB because of the arm's meshes.
"""

from __future__ import annotations

import mujoco
import numpy as np
from mujoco import batch


class SimBatch:
    """``nsim`` simulations of one model, addressed by element name."""

    def __init__(self, model: mujoco.MjModel, num_envs: int, num_threads: int = 0):
        self.model = model
        self.num_envs = num_envs
        self.batch = batch.Batch(model, nsim=num_envs, nthread=num_threads)

        self.qpos = self.batch.bind("qpos")
        self.qvel = self.batch.bind("qvel")
        self.ctrl = self.batch.bind("ctrl")
        self.time = self.batch.bind("time")

        self._qpos_adr: dict[str, int] = {}
        self._dof_adr: dict[str, int] = {}

    def qpos_address(self, joint: str) -> int:
        """Address of a joint's first position in ``qpos``."""
        if joint not in self._qpos_adr:
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, joint)
            assert jid >= 0, f"no joint named {joint!r} in the scene"
            self._qpos_adr[joint] = int(self.model.jnt_qposadr[jid])
        return self._qpos_adr[joint]

    def dof_address(self, joint: str) -> int:
        """Address of a joint's first degree of freedom in ``qvel``."""
        if joint not in self._dof_adr:
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, joint)
            assert jid >= 0, f"no joint named {joint!r} in the scene"
            self._dof_adr[joint] = int(self.model.jnt_dofadr[jid])
        return self._dof_adr[joint]

    def actuator_ids(self, actuators: tuple[str, ...]) -> np.ndarray:
        """Indices of the named actuators, in the order given."""
        ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, a) for a in actuators]
        assert all(i >= 0 for i in ids), f"missing actuators in {actuators}"
        return np.array(ids, dtype=np.intp)

    def step(self, nstep: int = 1) -> None:
        """Advance every simulation and make all derived fields current.

        ``mjSTAGE_ACC`` runs the full forward pass at the new state, which is
        what the force-based contact sensors need.
        """
        self.batch.step(nstep=nstep, stage=mujoco.mjtStage.mjSTAGE_ACC)

    def forward(self, ids: np.ndarray | None = None) -> None:
        """Recompute the derived fields of the given simulations."""
        self.batch.forward(ids=ids, stage=mujoco.mjtStage.mjSTAGE_ACC)

    def sensor(self, name: str) -> np.ndarray:
        """One sensor's output, ``(nsim, dim)``."""
        return self.batch.sensor(name).data

    def site_xpos(self, name: str) -> np.ndarray:
        """World position of a site, ``(nsim, 3)``."""
        return self.batch.site(name).xpos

    def body_xpos(self, name: str) -> np.ndarray:
        """World position of a body frame, ``(nsim, 3)``."""
        return self.batch.body(name).xpos

    def expand(self, name: str) -> np.ndarray:
        """Per-simulation values of a model field, ``(nsim, ...)``.

        Writing the returned array sets every simulation's value; the batch
        applies it before each call, so an absolute write never accumulates.
        """
        return self.batch.expand(name)
