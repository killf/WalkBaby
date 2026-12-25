"""测量 SO-101 的腕部相机覆盖范围与 FindCubeTask 终点可达范围。

运行 .venv/bin/python scripts/06_find_cube_workspace.py
添加 --write-mask 只生成 1 毫米工作空间掩码，无需已有文件。
以毫米为单位采样前方半平面。移除垃圾桶和干扰物，保留机械臂自遮挡与地面。
相机检测空桌面上 z=10 mm 的采样点。终点检测放置真实立方体后的静态姿态。
未找到可行姿态不等于不可达。输出图像、逐点 CSV 和可复验的关节角 NPZ。
"""

import argparse
from pathlib import Path

import cv2
import mujoco
import numpy as np

from walkbaby.scene.pick_cube import WORKSPACE_PATH
from walkbaby.scene.pick_cube import workspace_mask
from walkbaby.tasks.pick_cube import FindCubeTask


def scene():
    env = FindCubeTask()
    env.spec.delete(env.spec.body("trash"))
    env.m = env.spec.compile()
    env.d = mujoco.MjData(env.m)
    env.target_color = "cube"
    mujoco.mj_fwdPosition(env.m, env.d)
    return env


def collision_free(env):
    # 此场景仅允许立方体与地面接触。
    contacts = env.d.contact.geom
    return not contacts.size or np.all((contacts == env.m.geom("cube_geom").id) | (contacts == env.m.geom("ground_floor").id))


def scan(env, points, samples, seed):
    """记录每个网格点第一个通过视锥、射线和碰撞检查的相机姿态。"""
    rng = np.random.default_rng(seed)
    low, high = env.m.jnt_range[:6].T
    poses = np.full((len(points), 6), np.nan)
    env.d.joint("cube_joint").qpos[:3] = [-2, 0, 0.01]
    for q in rng.uniform(low, high, (samples, 6)):
        # 从初始姿态直线插值，最大关节步长 0.05 rad。
        for angles in np.linspace(q, np.zeros(6), 1 + int(np.ceil(np.abs(q).max() / 0.05))):
            env.d.qpos[:6] = angles
            mujoco.mj_fwdPosition(env.m, env.d)
            if not collision_free(env):
                break
        else:
            env.d.qpos[:6] = q
            mujoco.mj_fwdPosition(env.m, env.d)
            pending = np.flatnonzero(np.isnan(poses[:, 0]))
            env._grid = points[pending]
            visible, _ = env._view()
            poses[pending[visible]] = q
            if visible.all():
                break
    return poses


def inverse_kinematics(env, points, pitch, offset):
    """固定俯角和闭合角，从模型零位几何求肩部偏航、平面二连杆的两支解。"""
    closed = env.m.joint("gripper").range[0]
    env.d.qpos[:6] = [0, 0, 0, pitch, 0, closed]
    mujoco.mj_fwdPosition(env.m, env.d)
    base, upper, lower, wrist = (env.d.body(name).xpos for name in ("shoulder", "upper_arm", "lower_arm", "wrist"))
    tip = env.d.body("cube").xpos - env._tip_offset()
    aim = tip + 0.03 * env.d.site("gripper_frame").xmat[::3]
    # 偏航轴与指尖不共面，保留横向偏移。offset 为沿径向的对准误差。
    x, y, z = (points - base).T
    lateral = aim[1] - base[1]
    radius = np.sqrt(np.maximum(x * x + y * y - lateral * lateral, 0))
    pan = np.arctan2(lateral, radius) - np.arctan2(y, x)
    dx = radius + offset - (upper[0] - base[0]) - (aim[0] - wrist[0])
    dz = z - (upper[2] - base[2]) - (aim[2] - wrist[2])
    a, b = (lower - upper)[[0, 2]], (wrist - lower)[[0, 2]]
    l1, l2 = np.linalg.norm(a), np.linalg.norm(b)
    cosine = (dx * dx + dz * dz - l1 * l1 - l2 * l2) / (2 * l1 * l2)
    low, high = env.m.jnt_range[:6].T
    for bend in (-np.arccos(cosine.clip(-1, 1)), np.arccos(cosine.clip(-1, 1))):
        theta = np.arctan2(dz, dx) - np.arctan2(l2 * np.sin(bend), l1 + l2 * np.cos(bend))
        lift = np.arctan2(a[1], a[0]) - theta
        elbow = np.arctan2(b[1], b[0]) - np.arctan2(a[1], a[0]) - bend
        q = np.column_stack((pan, lift, elbow, pitch - lift - elbow, np.zeros_like(x), np.full_like(x, closed)))
        valid = (np.abs(cosine) <= 1) & ((q >= low) & (q <= high)).all(axis=1)
        yield np.flatnonzero(valid), q[valid]


def approach(env, points):
    """先验证标准抓取准备姿态，再在任务容差内搜索其他解。"""
    poses = np.full((len(points), 6), np.nan)
    env._grid = points[:0]  # 这里只需要检查目标的可见性。
    for pitch, offset in [(1.4, 0), (1.26, 0), (1.54, 0), (1.251, 0), (1.251, -0.009), (1.549, 0.009)]:
        pending = np.flatnonzero(np.isnan(poses[:, 0]))
        for indices, angles in inverse_kinematics(env, points[pending], pitch, offset):
            for i, q in zip(pending[indices], angles, strict=True):
                env.d.joint("cube_joint").qpos[:3] = points[i]
                env.d.qpos[:6] = q
                mujoco.mj_fwdPosition(env.m, env.d)
                if not collision_free(env):
                    continue
                # 不调用 reward，避免用待评估的越界规则过滤掉可行解。
                env._state = int(env._view()[1])
                if env.is_terminal():
                    poses[i] = q
    return poses


def replay(env, points, grasp, current):
    """对探索网格做动力学复验。-1 未测，0 本次动作未通过，1 通过。"""
    result = np.full(len(points), -1, dtype=int)
    for i in np.flatnonzero(current & np.isfinite(grasp[:, 0])):
        mujoco.mj_resetData(env.m, env.d)
        env.d.joint("cube_joint").qpos[:3] = points[i]
        env.d.ctrl[:] = grasp[i]
        mujoco.mj_step(env.m, env.d, round(1 / env.m.opt.timestep))
        mujoco.mj_fwdPosition(env.m, env.d)
        env._state = int(env._view()[1])
        moved = np.linalg.norm(env.d.body("cube").xpos - points[i])
        result[i] = env.is_terminal() and moved < 0.001
    return result


def draw(path, xy, step, masks, grid, rule):
    """俯视图，横轴为 y，纵轴为 x，坐标单位毫米。"""
    image = np.full((610, 2 * 950, 3), 250, np.uint8)
    for k, (title, mask) in enumerate(masks):
        left = 25 + 950 * k
        panel = image[65:516, left : left + 901]
        x, y = xy[mask].T
        dots = np.zeros(panel.shape[:2], np.uint8)
        dots[450 - x, 450 - y] = 1
        area = cv2.dilate(dots, np.ones((step, step), np.uint8))
        panel[area > 0] = (181, 213, 105)
        contours, _ = cv2.findContours(area, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(panel, contours, -1, (125, 134, 38), 1)
        dots.fill(0)
        x, y = xy[rule].T
        dots[450 - x, 450 - y] = 1
        area = cv2.dilate(dots, np.ones((step, step), np.uint8))
        contours, _ = cv2.findContours(area, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(panel, contours, -1, (15, 98, 235), 2)
        cv2.rectangle(panel, (250, 130), (650, 300), (64, 56, 46), 2)
        for x, y in grid:
            outside = not workspace_mask()[x, y + 450]
            cv2.circle(panel, (450 - y, 450 - x), 3, (16, 60, 205) if outside else (64, 56, 46), -1)
        cv2.putText(image, title, (left, 39), 0, 0.82, (64, 56, 46), 2, cv2.LINE_AA)
        for y in range(-400, 401, 100):
            cv2.putText(image, str(y), (left + 432 - y, 539), 0, 0.46, (64, 56, 46), 1, cv2.LINE_AA)
        for x in range(100, 451, 100):
            cv2.putText(panel, str(x), (2, 450 - x), 0, 0.45, (64, 56, 46), 1, cv2.LINE_AA)
    cv2.putText(image, "Top view (mm)    |    X forward, Y left    |    Black box: table    |    Orange: workspace mask    |    Red dots: rejected grid points", (30, 585), 0, 0.68, (64, 56, 46), 1, cv2.LINE_AA)
    if not cv2.imwrite(str(path), image):
        raise OSError(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step", type=int, choices=[1, 5], default=5, help="网格间距，毫米")
    parser.add_argument("--samples", type=int, default=4000, help="相机姿态采样数")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", type=Path, default=Path("logs/find_cube_workspace"))
    parser.add_argument("--write-mask", action="store_true", help="生成场景使用的 1 毫米可达掩码")
    args = parser.parse_args()
    if args.write_mask:
        args.step = 1
    if args.samples < 1:
        parser.error("--samples 必须为正数")
    args.out.mkdir(parents=True, exist_ok=True)
    env = scene()
    grid = np.rint(env._grid[:, :2] * 1000).astype(int)
    xy = np.mgrid[0 : 451 : args.step, -450 : 451 : args.step].reshape(2, -1).T
    points = np.column_stack((xy, np.full(len(xy), 10))) / 1000
    x, y = points[:, :2].T
    if args.write_mask:
        poses = approach(env, points)
        mask = np.isfinite(poses[:, 0]).reshape(451, 901)
        np.save(WORKSPACE_PATH, mask)
        print(f"{WORKSPACE_PATH}: {mask.sum()} / {mask.size}")
        return
    rule = workspace_mask()[xy[:, 0], xy[:, 1] + 450]
    table = (x >= 0.15) & (x <= 0.32) & (np.abs(y) <= 0.2)
    layout = rule & (np.minimum.reduce([x - 0.15, 0.32 - x, 0.2 - np.abs(y)]) >= 0.01 * np.sqrt(2))
    current = np.zeros(len(xy), bool)
    current[(grid[:, 0] // args.step) * (900 // args.step + 1) + (grid[:, 1] + 450) // args.step] = True
    camera = scan(env, points, args.samples, args.seed)
    grasp = approach(env, points)
    seen, reached = np.isfinite(camera[:, 0]), np.isfinite(grasp[:, 0])
    print(f"网格间距={args.step} mm")
    print("区域 / 总点数 / 相机可见 / 有抓取准备姿态 / 当前允许 / 有解但被拒 / 允许但未找到解")
    for label, mask in [("前方采样区", x >= 0), ("工作台", table), ("布局候选区", layout), ("探索网格", current)]:
        print(label, *(np.count_nonzero(mask & m) for m in (True, seen, reached, rule, reached & ~rule, rule & ~reached)))
    replayed = replay(env, points, grasp, current)
    print(f"探索网格单次控制复验（1 秒后达标且目标位移 < 1 mm）：{sum(replayed == 1)}/{sum(replayed >= 0)}，其中 {sum((replayed == 1) & ~rule)} 个在掩码外")
    np.savez_compressed(args.out / "poses.npz", xy_mm=xy, camera=camera, grasp=grasp)
    np.savetxt(args.out / "workspace.csv", np.column_stack((xy, seen, reached, rule, layout, current, replayed)), fmt="%d", delimiter=",", header="x_mm,y_mm,visible,grasp_pose,allowed,layout,grid,replay", comments="")
    draw(args.out / "workspace.png", xy, args.step, [("01    Wrist camera coverage", seen), ("02    Verified approach poses", reached)], grid, rule)
    print(args.out.resolve())


if __name__ == "__main__":
    main()
