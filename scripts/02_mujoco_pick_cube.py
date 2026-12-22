import os
import time

import mujoco
import mujoco.viewer

from walkbaby.mujoco_log import configure_log

configure_log()

xml_file = os.path.abspath(os.path.join(__file__, "../../src/walkbaby/scene/pick_cube.xml"))

spec = mujoco.MjSpec.from_file(xml_file, {})
spec.body("cube").pos = [0.27, -0.05, 0.015]
spec.geom("cube_geom").rgba = [0, 1, 0, 1]
spec.body("trash").pos = [0.19, 0.17, 0]
spec.geom("ground_floor").material = "ground_wood"

m = spec.compile()
d = mujoco.MjData(m)

with mujoco.viewer.launch_passive(m, d) as viewer:
    while viewer.is_running():
        step_start = time.time()

        mujoco.mj_step(m, d, 1)
        viewer.sync()

        interval = m.opt.timestep - (time.time() - step_start)
        if interval > 0:
            time.sleep(interval)
