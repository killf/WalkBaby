"""生成按 5 个控制步采样的成功拾取示范。"""
import argparse
import gc
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np

from walkbaby.tasks.pick_cube import PickCubeEnv


def solve(model, data, target, opening, distance, pitch):
    """在独立的 MuJoCo 状态中求解夹爪姿态。"""
    x, y, _ = target - model.body("shoulder").pos
    q = data.qpos[:6]
    q[:] = (-np.arctan2(y, x), -0.4, 0.5, pitch - 0.1, 0, opening)
    jac = np.empty((3, model.nv))
    for _ in range(8):
        mujoco.mj_fwdPosition(model, data)
        tip = (data.geom("fixed_jaw_sph_tip1").xpos + data.geom("moving_jaw_sph_tip1").xpos) / 2
        point = tip + distance * data.site("gripper_frame").xmat.reshape(3, 3)[:, 0]
        delta = target - point
        if np.linalg.norm(delta) < 1e-5:
            break
        mujoco.mj_jac(model, data, jac, None, point, model.body("gripper").id)
        jac[:, 1:3] -= jac[:, 3:4]
        q[:3] += np.linalg.solve(jac[:, :3], delta)
        q[3] = pitch - q[1] - q[2]
    return q.copy()


def actions(env):
    low, high = env.m.jnt_range[:6].T

    def move(goal, steps, smooth=False):
        start = env.d.ctrl.copy()
        for i in range(steps):
            f = min(1, (i + 1) / (steps * 0.75))
            if smooth:
                f = 0.5 - 0.5 * np.cos(np.pi * f)
            yield np.clip(2 * (start + f * (goal - start) - low) / (high - low) - 1, -1, 1)

    # 先统一观察工作台，避免初始画面相同却直接向不同目标运动。
    yield from move(np.array([0.05, -0.84, -0.07, 1.64, -1.57, 0.32]), 30, True)
    cube = env.d.geom(f"{env.target_color}_geom")
    cam = env.d.cam("wrist_cam")
    ray = cube.xpos - cam.xpos
    x, y, z = ray @ cam.xmat.reshape(3, 3)
    h = -z * np.tan(np.deg2rad(env.m.cam_fovy[cam.id] / 2))
    hit = np.empty(1, dtype=np.int32)
    mujoco.mj_ray(env.m, env.d, cam.xpos, ray / np.linalg.norm(ray), None, True, env.m.cam_bodyid[cam.id], hit)
    if abs(x) >= h * env.width / env.height or abs(y) >= h or hit[0] != cube.id:
        return

    ref = mujoco.MjData(env.m)
    target = cube.xpos.copy()
    pitch = 1.4 if np.linalg.norm((target - env.m.body("shoulder").pos)[:2]) <= 0.28 else 1.251
    for opening, distance, steps in [(0.32, 0.03, 40), (0.32, -0.005, 10), (0.06, -0.005, 12),
                                     (0.04, -0.005, 8), (0.04, 0.07, 25)]:
        yield from move(solve(env.m, ref, target, opening, distance, pitch), steps, steps == 40)
    target = env.d.body("trash").xpos + [0, 0, env.task_reward._rim_height + 0.06]
    goal = solve(env.m, ref, target, 0.06, 0, 1.2)
    yield from move(goal, 50, True)
    goal[5] = 0.6
    yield from move(goal, 35)


def collect(seed):
    gc.collect()  # 及时释放上一回合互相引用的环境和奖励计算器。
    with PickCubeEnv(height=96, width=128) as env:
        env.spec.visual.quality.shadowsize = 256
        obs, _ = env.reset(seed=seed)
        env.r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = False
        images, states, controls = [], [], []
        for action in actions(env):
            if env.current_step % 5 == 0:
                images.append(env.render())
                states.append(np.concatenate((obs["qpos"], obs["qvel"])))
            controls.append(action)
            obs, _, done, truncated, _ = env.step(action)
            if done or truncated:
                break
        if env.task_reward.end_reason != "success":
            return None
        return dict(seed=seed, target=env.target_color, image=np.asarray(images), state=np.asarray(states, dtype=np.float32),
                    action=np.asarray(controls), score=env.task_reward.total_reward)


def generate(out, count, workers):
    out.mkdir(parents=True, exist_ok=True)
    saved = len(list(out.glob("*.npz")))
    seed = max((int(p.stem) for p in out.glob("*.npz")), default=9999) + 1
    with ProcessPoolExecutor(max_workers=workers) as pool:
        while saved < count:
            end = seed + min(4 * workers, count - saved)
            for episode in pool.map(collect, range(seed, end)):
                if episode is None:
                    continue
                path = out / f"{episode['seed']}.npz"
                temp = path.with_suffix(".tmp")
                with temp.open("wb") as f:
                    np.savez(f, **episode)
                temp.replace(path)
                saved += 1
            print(f"{saved}/{count} successful episodes, next seed {end}", flush=True)
            seed = end


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/pretrain"))
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=5)
    generate(**vars(parser.parse_args()))
