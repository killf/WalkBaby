import sys
import time

import cv2
import mujoco
import mujoco.viewer

from walkbaby.scene.pick_cube import SCENE_XML

spec = mujoco.MjSpec.from_file(str(SCENE_XML), {})
spec.body("cube").pos = [0.27, -0.05, 0.015]
spec.geom("cube_geom").rgba = [0, 1, 0, 1]
spec.body("trash").pos = [0.19, 0.17, 0]
spec.geom("ground_floor").material = "ground_wood"

m = spec.compile()
d = mujoco.MjData(m)


def interact():
    with mujoco.viewer.launch_passive(m, d) as viewer:
        while viewer.is_running():
            step_start = time.time()

            mujoco.mj_step(m, d, 1)
            viewer.sync()

            interval = m.opt.timestep - (time.time() - step_start)
            if interval > 0:
                time.sleep(interval)


def render(width=640, height=480, fps=25):
    # 定义视频输出
    video_writer = cv2.VideoWriter("test.mp4", 1983148141, fps, (width, height))
    if not video_writer.isOpened():
        raise RuntimeError("无法写入视频")

    # 定义自由相机
    cam = mujoco.MjvCamera()
    cam.lookat[:] = (0.2, 0.1, 0)
    cam.distance = 0.9

    # 开始仿真
    n = int(1 / m.opt.timestep / fps)
    with mujoco.Renderer(m, height=height, width=width) as r:
        for _ in range(fps * 5):
            mujoco.mj_step(m, d, n)
            r.update_scene(d, camera=cam)
            video_writer.write(cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR))
    video_writer.release()


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '-i':
        interact()
    else:
        render()
