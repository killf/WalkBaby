"""Rendering the wrist camera for one simulation.

Two things make the picture cheap enough to take on every policy step:

* **Bucket culling.** MuJoCo draws every mesh in the scene whether or not it
  reaches the picture. The arm's 400k triangles are the whole cost, and the
  wrist camera sees the gripper and the table, so the links behind the camera
  are hidden per frame through ``geomgroup`` (see ``scene.py``).
* **One readback.** Reading pixels back is nearly free (0.4 ms for a 768x1024
  framebuffer), so the frame is drawn once and read in a single call.

The renderer keeps its own ``MjData``: it only needs the positions, and the
simulation's data must not be disturbed by the render pass.
"""

from __future__ import annotations

import mujoco
import numpy as np

from walkbaby.scene import assemble as scene_cfg


class _Culler:
    """Which render groups can reach the picture, from a bounding-sphere test."""

    def __init__(self, model: mujoco.MjModel, camera_id: int, height: int, width: int):
        self.camera_id = camera_id
        self.znear = float(model.vis.map.znear)
        tan_v = np.tan(np.deg2rad(model.cam_fovy[camera_id]) / 2.0)
        tan_h = tan_v * width / height
        ch, sh = 1.0 / np.hypot(1.0, tan_h), tan_h / np.hypot(1.0, tan_h)
        cv, sv = 1.0 / np.hypot(1.0, tan_v), tan_v / np.hypot(1.0, tan_v)
        # Inward plane normals in camera space (x right, y up, -z forward).
        self.normals = np.array([
            [-ch, 0.0, sh],
            [ch, 0.0, sh],
            [0.0, -cv, sv],
            [0.0, cv, sv],
        ])

        buckets = [
            geom
            for geom in range(model.ngeom)
            if model.geom_group[geom]
            not in (scene_cfg.RENDER_GROUP_ALWAYS, scene_cfg.RENDER_GROUP_HIDDEN)
        ]
        self.geoms = np.array(buckets, dtype=int)
        self.groups = model.geom_group[self.geoms]
        self.rbound = model.geom_rbound[self.geoms]
        self.bucket_groups = np.unique(self.groups)

    def mask(self, data: mujoco.MjData) -> np.ndarray:
        """The ``geomgroup`` mask that hides the links out of the picture."""
        visible = np.ones(6, dtype=bool)
        visible[scene_cfg.RENDER_GROUP_HIDDEN] = False
        if self.geoms.size == 0:
            return visible
        cam_pos = data.cam_xpos[self.camera_id]
        cam_mat = data.cam_xmat[self.camera_id].reshape(3, 3)
        rel = (data.geom_xpos[self.geoms] - cam_pos) @ cam_mat
        depth = np.stack([rel[:, 0], rel[:, 1], -rel[:, 2]], axis=1)
        inside = depth[:, 2] >= self.znear - self.rbound
        inside &= (depth @ self.normals.T >= -self.rbound[:, None]).all(axis=1)
        for group in self.bucket_groups:
            visible[group] = inside[self.groups == group].any()
        return visible


class CameraRenderer:
    """Renders one fixed camera for one simulation state."""

    def __init__(
        self,
        model: mujoco.MjModel,
        camera: str,
        height: int,
        width: int,
        shadows: bool = False,
    ):
        self.model = model
        self.height = height
        self.width = width
        self.shadows = shadows
        self.camera_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
        assert self.camera_id >= 0, f"no camera named {camera!r} in the scene"

        self.gl = mujoco.GLContext(width, height)
        self.gl.make_current()

        self.option = mujoco.MjvOption()
        self.camera = mujoco.MjvCamera()
        self.camera.type = mujoco.mjtCamera.mjCAMERA_FIXED
        self.camera.fixedcamid = self.camera_id
        self.scene = mujoco.MjvScene(model, maxgeom=1000)
        self.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = int(shadows)
        self.context = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150)
        # The textures live on the GPU only once they are uploaded, and the
        # upload happens per context.
        for texture in range(model.ntex):
            mujoco.mjr_uploadTexture(model, self.context, texture)
        self.rect = mujoco.MjrRect(0, 0, width, height)
        self.data = mujoco.MjData(model)
        self.buffer = np.zeros((height, width, 3), dtype=np.uint8)
        self.culler = _Culler(model, self.camera_id, height, width)

    def render(self, qpos: np.ndarray) -> np.ndarray:
        """The camera's view of one state, ``(height, width, 3)`` in RGB."""
        # The context has to be current: a GL object belongs to the context it
        # was created in, and another renderer may have taken over since.
        self.gl.make_current()
        self.data.qpos[:] = qpos
        # The position stage is all the renderer reads; mj_kinematics alone
        # leaves the geoms unplaced and the frame comes out black.
        mujoco.mj_fwdPosition(self.model, self.data)
        self.option.geomgroup[:] = self.culler.mask(self.data)
        mujoco.mjv_updateScene(
            self.model,
            self.data,
            self.option,
            None,
            self.camera,
            mujoco.mjtCatBit.mjCAT_ALL,
            self.scene,
        )
        mujoco.mjr_render(self.rect, self.scene, self.context)
        mujoco.mjr_readPixels(self.buffer, None, self.rect, self.context)
        # The readback is bottom-up; a camera delivers top-down.
        return self.buffer[::-1].copy()

    def close(self) -> None:
        """Release the GL context."""
        self.gl.free()
