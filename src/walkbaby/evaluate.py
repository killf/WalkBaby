"""在相同场景下评估 ACT + SAC 策略，按初始姿态、可见性和距离分组。"""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from walkbaby.model import load_policy
from walkbaby.rollout import distance_mm
from walkbaby.rollout import observe
from walkbaby.tasks.pick_cube import PickCubeEnv


def motion_metrics(actions, positions, chunk_starts):
    """positions 含初始姿态。段首动作与上一步比较，首段的第一步不参与跨段统计。"""
    commands = np.asarray(actions, dtype=np.float64)
    changes = np.diff(commands, axis=0)
    joint_changes = np.diff(np.asarray(positions), axis=0)
    boundary = np.asarray(chunk_starts, dtype=bool)[1:]
    metrics = {
        "action_mae": np.abs(changes).mean() if changes.size else 0.0,
        "action_abs": np.abs(commands).mean(),
        "action_range": np.ptp(commands, axis=0).mean(),
        "joint_mae_rad": np.abs(joint_changes).mean(),
        "joint_range_rad": np.ptp(positions, axis=0).mean(),
    }
    for name, mask in (("within", ~boundary), ("between", boundary)):
        metrics[f"{name}_pairs"] = int(mask.sum())
        for kind, delta in (("action", changes[mask]), ("joint_rad", joint_changes[1:][mask])):
            metrics[f"{name}_{kind}_mae"] = np.abs(delta).mean() if delta.size else None
            metrics[f"{name}_{kind}_mse"] = np.square(delta).mean() if delta.size else None
    return metrics


@torch.no_grad()
def evaluate_episode(env, policy, seed, overhead, device):
    env.delta_rad = policy.config.delta_rad
    env.reset(seed=seed)
    if overhead:
        # 固定的俯视姿态，不根据目标位置调整。重新计算相机位置和初始奖励。
        env.d.qpos[:6] = env.d.ctrl[:] = [0, -0.5, 0.2, 1.5, 0, 0.3]
        env.initialize(env.spec)
    task = env.task_reward
    initial = closest = distance_mm(env)
    peak = task.progress
    initial_score = task.total_reward
    visible = task._last_seen == 0
    actions, starts = [], []
    positions = [env.d.qpos[:6].copy()]
    grasped = False
    state = previous_action = None
    while task.end_reason is None:
        state = policy.prepare_observation(observe(env, device), state, previous_action)
        prediction = policy.predict_action_chunk(state)
        previous_action = prediction[:, -1]
        chunk = prediction[0].cpu().numpy()
        for i, action in enumerate(chunk):
            _, _, done, truncated, _ = env.step(action)
            actions.append(action)
            starts.append(i == 0)
            positions.append(env.d.qpos[:6].copy())
            closest = min(closest, distance_mm(env))
            peak = max(peak, task.progress)
            grasped |= task._last_grasp is not None
            if done or truncated:
                break
    valid = task.end_reason in ("timeout", "success")
    return dict(seed=seed, pose="overhead" if overhead else "default", target=env.target_color, delta_rad=env.delta_rad,
                peak_progress=peak, end_progress=task.progress, total_reward=task.total_reward - initial_score,
                reached_near=valid and peak >= 2, end_near=valid and task.progress >= 2, failed=not valid,
                initial_visible=visible, initial_mm=initial, min_mm=closest,
                seen=task._last_seen is not None, end_visible=task._last_seen == env.current_step,
                end_mm=distance_mm(env), grasped=grasped, lifted=task.lifted,
                success=task.end_reason == "success", end_reason=task.end_reason, steps=env.current_step,
                near_60mm=closest <= 60, **motion_metrics(actions, positions, starts))


def summarize(rows):
    columns = ("seen", "end_visible", "end_mm", "near_60mm", "reached_near", "end_near", "failed", "total_reward",
               "grasped", "lifted", "success", "min_mm", "action_mae", "action_abs",
               "action_range", "joint_mae_rad", "joint_range_rad", "within_action_mae", "within_action_mse",
               "between_action_mae", "between_action_mse", "within_joint_rad_mae", "between_joint_rad_mae")
    print("pose", "initial_visible", "distance", "n", *columns, sep=",")
    groups = {}
    for row in rows:
        pose = row["pose"]
        groups.setdefault((pose, "all", "all"), []).append(row)
        key = (pose, row["initial_visible"], "<300mm" if row["initial_mm"] < 300 else ">=300mm")
        groups.setdefault(key, []).append(row)
    for key, group in groups.items():
        means = []
        for column in columns:
            values = [row[column] for row in group if row[column] is not None]
            means.append(round(float(np.mean(values)), 7) if values else "")
        print(*key, len(group), *means, sep=",")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, default=Path("logs/comparison.csv"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--max-steps", type=int, default=PickCubeEnv.control_hz, help="每个场景最多执行的控制步数，默认 25")
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--include-overhead", action="store_true", help="另测同一批场景在固定俯视起点的表现")
    parser.add_argument("--no-msaa", action="store_true", help="关闭离屏多重采样，减小 EGL 重渲染的像素差异")
    args = parser.parse_args()
    if args.episodes < 1 or args.max_steps < 1:
        parser.error("--episodes 和 --max-steps 必须为正")
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x", newline="") as log:
        writer = None
        for path in args.checkpoints:
            policy = load_policy(path, args.device)
            policy.eval()
            rows = []
            for overhead in ([False, True] if args.include_overhead else [False]):
                with PickCubeEnv(height=96, width=128, max_steps=args.max_steps, offsamples=0 if args.no_msaa else None) as env:
                    for seed in range(args.seed, args.seed + args.episodes):
                        row = {"checkpoint": str(path), **evaluate_episode(env, policy, seed, overhead, args.device),
                               "offsamples": env.m.vis.quality.offsamples}
                        if writer is None:
                            writer = csv.DictWriter(log, fieldnames=list(row))
                            writer.writeheader()
                        writer.writerow(row)
                        log.flush()
                        rows.append(row)
            print(path)
            summarize(rows)


if __name__ == "__main__":
    main()
