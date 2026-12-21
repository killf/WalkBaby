"""在 MuJoCo viewer 里看拾取立方体的场景。

环境掌管模型、data 和场景的随机化，所以 viewer 只是把物理往前推，把环境手里的东西画出来。

python scripts/01_mujoco_viewer.py
"""

import mujoco.viewer

from walkbaby.tasks import pick_cube

env = pick_cube.PickCubeEnv(render=False)
with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
    while viewer.is_running():
        env.step_idle()
        viewer.sync()
