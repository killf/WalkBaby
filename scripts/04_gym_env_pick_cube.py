import numpy as np
import mujoco
import cv2

from walkbaby.tasks.pick_cube import PickCubeEnv

# Initialize the environment
env = PickCubeEnv()

# Reset the environment to generate the first observation
env.reset(seed=42)

# Init video writer
video_writer = cv2.VideoWriter("test.mp4", 1983148141, 25, (640, 480 * 2))
if not video_writer.isOpened():
    raise RuntimeError("无法写入视频")

# Define free camera
cam = mujoco.MjvCamera()
cam.lookat[:] = (0.2, 0.1, 0)
cam.distance = 0.9

# GO
with mujoco.Renderer(env.m, height=480, width=640) as r:
    action = np.array([0, -0.2, -0.5, 1, 0, -1], dtype=np.float32)
    for _ in range(2 * 25):
        env.step(action)
        r.update_scene(env.d, camera=cam)
        canvas = np.concatenate((env.render(), r.render()), axis=0)
        video_writer.write(cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))

# Close
video_writer.release()
env.close()
