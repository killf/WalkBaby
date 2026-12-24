import numpy as np
import cv2

from walkbaby.tasks.pick_cube import PickCubeEnv

# Initialize the environment
env = PickCubeEnv()

# Reset the environment to generate the first observation
env.reset(seed=42)

# Init video writer
video_writer = cv2.VideoWriter("test.mp4", 1983148141, 25, (640, 480))
if not video_writer.isOpened():
    raise RuntimeError("无法写入视频")

# GO
action = np.array([0, -1, 0, 0, 0, 0], dtype=np.float32)
for _ in range(2 * 25):
    env.step(action)
    video_writer.write(cv2.cvtColor(env.render(), cv2.COLOR_RGB2BGR))

# Close
video_writer.release()
env.close()
