import time
import mujoco
import mujoco.viewer

from walkbaby.scene import assemble
from walkbaby.scene import so101

config = assemble.SceneConfig()
m = assemble.build_model(config)
d = mujoco.MjData(m)

# 位置伺服：qpos 和 ctrl 都要设到 HOME，否则手臂从 qpos0=0 甩到零位
for joint, value in so101.HOME_JOINT_POS.items():
    jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, so101.name(joint))
    d.qpos[m.jnt_qposadr[jid]] = value
    aid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, so101.name(joint))
    d.ctrl[aid] = value
mujoco.mj_forward(m, d)

with mujoco.viewer.launch_passive(m, d) as viewer:
    # 桌面在 z=0.75，不改 lookat 的话默认相机对着原点，手臂会偏出画面
    viewer.cam.lookat[:] = (0.2, 0.0, config.table_height)
    viewer.cam.distance = 1.0
    viewer.cam.elevation = -25
    viewer.cam.azimuth = 120

    viewer.opt.geomgroup[3] = 0
    viewer.opt.geomgroup[:] = 1

    while viewer.is_running():
        step_start = time.time()
        mujoco.mj_step(m, d, 1)
        viewer.sync()

        if (interval := m.opt.timestep - (time.time() - step_start)) > 0:
            time.sleep(interval)
