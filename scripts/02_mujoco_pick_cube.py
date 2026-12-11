import mujoco.viewer
import mujoco
import time

m = mujoco.MjModel.from_xml_path("src/walkbaby/scene/pick_cube.xml", {})
d = mujoco.MjData(m)

with mujoco.viewer.launch_passive(m, d) as viewer:
    while viewer.is_running():
        step_start = time.time()

        mujoco.mj_step(m, d, 1)
        viewer.sync()

        interval = m.opt.timestep - (time.time() - step_start)
        if interval > 0:
            time.sleep(interval)
