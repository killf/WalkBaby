"""Fixed-camera rendering for many simulations.

Three things make this fast enough to render every environment on every policy
step:

* **Tiling.** Reading pixels back is nearly free (0.4 ms for a 768x1024
  framebuffer), so a batch of simulations is drawn into the tiles of one large
  framebuffer and read back once. ``mjr_readPixels`` writes its viewport
  contiguously, so the whole framebuffer is read in one call and sliced here.
* **Bucket culling.** MuJoCo draws every mesh in the scene whether or not it
  reaches the picture. The arm's 400k triangles are the whole cost, and the
  wrist camera sees the gripper and the table, so the links behind the camera
  are hidden per environment through ``geomgroup`` (see ``scene.py``).
* **One GL context per render thread.** A context can only be current on one
  thread, so every thread owns its context, scene and pixel buffer. GLFW
  context creation is not thread-safe, so contexts are created under a lock.

Measured on the development machine: 256 environments of the pick-cube scene in
62 ms per policy step, of which the drawing is 99 %. Extra render threads do not
help, because the GPU is already the bottleneck.

Destroying a context while another one is current corrupts the survivor: its
GL objects are freed through the wrong context and it silently renders nothing.
A renderer therefore frees its contexts only after the last frame.
"""

from __future__ import annotations

import queue
import threading

import mujoco
import numpy as np

from walkbaby.sim import scene as scene_cfg

Job = tuple[np.ndarray, np.ndarray, int, int, threading.Event] | None

_CONTEXT_LOCK = threading.Lock()
"""Serialises ``mujoco.GLContext``, whose GLFW backend calls ``glfwInit``."""


class _Culler:
    """Per-environment ``geomgroup`` mask from a bounding-sphere frustum test."""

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

        buckets = [g for g in range(model.ngeom) if model.geom_group[g] not in
                   (scene_cfg.RENDER_GROUP_ALWAYS, scene_cfg.RENDER_GROUP_HIDDEN)]
        self.geoms = np.array(buckets, dtype=int)
        self.groups = model.geom_group[self.geoms]
        self.rbound = model.geom_rbound[self.geoms]
        self.bucket_groups = np.unique(self.groups)

    def mask(self, data: mujoco.MjData) -> np.ndarray:
        """Which render groups can reach the picture from this state."""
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


class _GLRenderer:
    """One GL context and everything the classic renderer needs with it."""

    def __init__(self, spec: "CameraRenderer"):
        self.spec = spec
        rows, cols = spec.tiles
        self.cols = cols
        self.tiles = rows * cols
        self.buf_w = cols * spec.width
        self.buf_h = rows * spec.height

        # Created here, on the thread that will use it.
        with _CONTEXT_LOCK:
            self.gl = mujoco.GLContext(self.buf_w, self.buf_h)
        self.gl.make_current()

        self.option = mujoco.MjvOption()
        self.camera = mujoco.MjvCamera()
        self.camera.type = mujoco.mjtCamera.mjCAMERA_FIXED
        self.camera.fixedcamid = spec.camera_id
        self.scene = mujoco.MjvScene(spec.model, maxgeom=1000)
        self.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = int(spec.shadows)
        self.context = mujoco.MjrContext(spec.model, mujoco.mjtFontScale.mjFONTSCALE_150)
        self.full = mujoco.MjrRect(0, 0, self.buf_w, self.buf_h)
        self.data = mujoco.MjData(spec.model)
        self.buffer = np.zeros((self.buf_h, self.buf_w, 3), dtype=np.uint8)
        self.culler = _Culler(spec.model, spec.camera_id, spec.height, spec.width)

    def render(self, qpos: np.ndarray, start: int, count: int, out: np.ndarray, base: int) -> None:
        """Render ``qpos[start:start+count]`` into ``out[base:base+count]``."""
        model = self.spec.model
        tile_h, tile_w = self.spec.height, self.spec.width
        for i in range(count):
            self.data.qpos[:] = qpos[start + i]
            # The position stage is all the renderer reads; mj_kinematics alone
            # leaves the geoms unplaced and the frame comes out black.
            mujoco.mj_fwdPosition(model, self.data)
            self.option.geomgroup[:] = self.culler.mask(self.data)
            mujoco.mjv_updateScene(
                model,
                self.data,
                self.option,
                None,
                self.camera,
                mujoco.mjtCatBit.mjCAT_ALL,
                self.scene,
            )
            row, col = divmod(i, self.cols)
            # Viewports have their origin at the bottom left.
            mujoco.mjr_render(
                mujoco.MjrRect(col * tile_w, row * tile_h, tile_w, tile_h),
                self.scene,
                self.context,
            )
        mujoco.mjr_readPixels(self.buffer, None, self.full, self.context)
        for i in range(count):
            row, col = divmod(i, self.cols)
            tile = self.buffer[
                row * tile_h : (row + 1) * tile_h, col * tile_w : (col + 1) * tile_w
            ]
            # The readback is bottom-up; a camera delivers top-down.
            out[base + i] = tile[::-1]

    def free(self) -> None:
        self.gl.free()


class _RenderThread(threading.Thread):
    """One GL context, rendering the slices handed to it."""

    def __init__(self, renderer: "CameraRenderer"):
        super().__init__(daemon=True)
        self.renderer = renderer
        self.queue: queue.Queue[Job] = queue.Queue()

    def run(self) -> None:
        gl = _GLRenderer(self.renderer)
        while (job := self.queue.get()) is not None:
            qpos, out, start, stop, done = job
            for base in range(start, stop, gl.tiles):
                gl.render(qpos, base, min(gl.tiles, stop - base), out, base)
            done.set()
        gl.free()


class CameraRenderer:
    """Renders one fixed camera for a stack of simulation states.

    ``tiles`` is the ``(rows, cols)`` grid one framebuffer is split into; a
    larger grid amortises the readback over more environments at the cost of a
    bigger buffer.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        camera: str,
        height: int,
        width: int,
        num_threads: int = 1,
        tiles: tuple[int, int] = (8, 8),
        shadows: bool = False,
    ):
        self.model = model
        self.height = height
        self.width = width
        self.tiles = tiles
        self.shadows = shadows
        self.camera_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
        assert self.camera_id >= 0, f"no camera named {camera!r} in the scene"

        self._threads = [_RenderThread(self) for _ in range(max(1, num_threads))]
        self._started = False

    def render(self, qpos: np.ndarray, out: np.ndarray | None = None) -> np.ndarray:
        """Render every row of ``qpos``, ``(nsim, nq)`` -> ``(nsim, h, w, 3)``.

        ``qpos`` must not change while this runs.
        """
        if not self._started:
            for thread in self._threads:
                thread.start()
            self._started = True

        nsim = qpos.shape[0]
        if out is None:
            out = np.empty((nsim, self.height, self.width, 3), dtype=np.uint8)
        bounds = np.linspace(0, nsim, len(self._threads) + 1).astype(int)
        events = []
        for thread, start, stop in zip(self._threads, bounds[:-1], bounds[1:]):
            if stop <= start:
                continue
            done = threading.Event()
            thread.queue.put((qpos, out, int(start), int(stop), done))
            events.append(done)
        for done in events:
            done.wait()
        return out

    def close(self) -> None:
        """Stop the render threads; each frees its own GL context."""
        if not self._started:
            return
        for thread in self._threads:
            thread.queue.put(None)
        for thread in self._threads:
            thread.join()
        self._started = False
