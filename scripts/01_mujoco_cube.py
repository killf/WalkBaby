import mujoco.viewer
import mujoco
import time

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

with mujoco.viewer.launch_passive(m, d) as viewer:
    while viewer.is_running():
        step_start = time.time()

        mujoco.mj_step(m, d, 1)
        viewer.sync()

        interval = m.opt.timestep - (time.time() - step_start)
        if interval > 0:
            time.sleep(interval)
