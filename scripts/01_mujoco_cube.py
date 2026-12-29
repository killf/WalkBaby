import sys
import time

import cv2
import mujoco
import mujoco.viewer

xml = """
<mujoco>
  <worldbody>
    <light diffuse=".5 .5 .5" pos="0 0 3" dir="0 0 -1"/>
    <geom type="plane" size="1 1 0.1" rgba=".9 1 1 1"/>
    <body pos="0 0 1">
      <joint type="free"/>
      <geom type="box" size=".1 .1 .1" rgba=".9 0 0 1" solref="0.02 0.1"/>
    </body>
  </worldbody>
</mujoco>
"""

m = mujoco.MjModel.from_xml_string(xml, {})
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
    video_writer = cv2.VideoWriter("test.mp4", 1983148141, fps, (width, height))
    if not video_writer.isOpened():
        raise RuntimeError("无法写入视频")

    n = int(1 / m.opt.timestep / fps)
    with mujoco.Renderer(m, height=height, width=width) as r:
        for _ in range(fps * 5):
            mujoco.mj_step(m, d, n)
            r.update_scene(d)
            video_writer.write(cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR))
    video_writer.release()


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '-i':
        interact()
    else:
        render()
