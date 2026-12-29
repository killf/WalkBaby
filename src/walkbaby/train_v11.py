"""V11 通过可微的世界模型和隐空间场优化 ACT。独立于 V10 的 SAC 训练入口。"""
import argparse
import csv
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from walkbaby.curriculum import Curriculum
from walkbaby.fields import FieldConfig
from walkbaby.fields import ReferenceBank
from walkbaby.fields import actor_objective
from walkbaby.joint_world import JointReplay
from walkbaby.model import FieldACTPolicy
from walkbaby.rollout import SuccessPool
from walkbaby.rollout import distance_mm
from walkbaby.rollout import observe
from walkbaby.tasks.pick_cube import PickCubeEnv

DEFAULT_FIELD = FieldConfig()
WORLD_METRICS = ("world_visual_mse", "world_joint_mse", "world_repeat_visual_mse", "world_repeat_joint_mse",
                 "world_spread_penalty", "visual_std", "joint_std", "action_std")
ACTOR_METRICS = ("actor_loss", "attraction", "novelty", "incident", "mean_square", "grad_norm")


def update_actor(policy, optimizer, state, field, config):
    optimizer.zero_grad(set_to_none=True)
    loss, metrics = actor_objective(policy, state, field, config)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(policy.actor.parameters(), 1., error_if_nonfinite=True)
    metrics.update(actor_loss=loss, grad_norm=norm)
    values = torch.stack([metrics[key] for key in ACTOR_METRICS]).detach()
    if not torch.isfinite(values).all():
        raise FloatingPointError("ACT 想象更新出现非有限值")
    optimizer.step()
    return values


def train(steps: int, device: str, out: Path, seed: int = 0, *, batch_size: int = 64, buffer_capacity: int = 10_000,
          save_every: int = 10_000, actor_lr: float = 3e-5, warmup_episodes: int = 64,
          success_replay_rate: float = 0.2, world_model: Path | None = None,
          long_transport: bool = True, field: FieldConfig = DEFAULT_FIELD) -> FieldACTPolicy:
    if min(steps, batch_size) < 1 or buffer_capacity < batch_size or min(save_every, warmup_episodes) < 0:
        raise ValueError("请检查训练步数、批量、回放容量、预热局数及存档间隔")
    if not math.isfinite(actor_lr) or actor_lr <= 0 or not 0 <= success_replay_rate <= 1:
        raise ValueError("请检查 ACT 学习率和成功复习比例")
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"{out} 已有文件，请指定空的 --out 目录")
    torch.manual_seed(seed)
    np.random.seed(seed)
    policy = FieldACTPolicy(device)
    if world_model is not None:
        policy.perception.load_state_dict(load_file(world_model), strict=True)
    optimizer = torch.optim.Adam(policy.actor.parameters(), lr=actor_lr)
    # 与奖励场的参考帧保持同一最近时间窗口。
    replay = JointReplay(policy.perception, buffer_capacity, device, seed, top_fraction=0.0)
    # 只从真实轨迹更新动力学。每次更新后，重算场和后续采样所需的状态。
    scene_stream, duration_stream, reference_stream = np.random.SeedSequence(seed).spawn(3)
    scenes = np.random.default_rng(scene_stream)
    durations = np.random.default_rng(duration_stream)
    bank = ReferenceBank(buffer_capacity, reference_stream)
    pool = SuccessPool(out, seed, success_replay_rate)
    schedule = Curriculum(long_transport=long_transport)
    settings = dict(algorithm="act_field_v11", device=device, seed=seed, steps=steps, control_hz=PickCubeEnv.control_hz,
                    reward_version="sparse_v7", batch_size=batch_size, buffer_capacity=buffer_capacity, save_every=save_every,
                    success_replay_rate=success_replay_rate, actor_lr=actor_lr, warmup_episodes=warmup_episodes,
                    world_model=str(world_model.resolve()) if world_model else "random",
                    world_lr=replay.world_lr, encoder_lr=replay.encoder_lr, world_updates_per_episode=1,
                    replay_group_size=replay.group_size, curriculum=schedule.config(), field=asdict(field))
    with (out / "v11.json").open("x") as metadata:
        metadata.write(json.dumps(settings, indent=2) + "\n")

    def checkpoint(step):
        path = out / "checkpoints" / str(step)
        policy.save_pretrained(path)
        (path / "success_pool.json").write_bytes(pool.path.read_bytes())

    columns = ("step", "episode_id", "episode_step", "scene_seed", "success_replay", "target", "reward",
               "total_reward", "end_progress", "abnormal_cost", "seen", "end_visible", "min_mm", "end_mm",
               "lifted", "end_reason", "buffer_size", "updates", "wall_seconds", "start_progress", "peak_progress",
               "positive_steps", "negative_steps", "episode_limit", "curriculum_stage", "phase",
               "world_updates", "world_loss", *WORLD_METRICS, *ACTOR_METRICS)
    step = episode = updates = 0
    current_field = None
    with PickCubeEnv(height=96, width=128) as env, (out / "progress.csv").open("x", newline="") as log:
        writer = csv.DictWriter(log, fieldnames=columns)
        writer.writeheader()
        started = time.monotonic()
        while step < steps:
            episode += 1
            seed_i, review = pool.choose(seed if episode == 1 else int(scenes.integers(2**32, 2**63)))
            stage = schedule.current
            env.max_steps = int(durations.integers(stage.min_steps, stage.max_steps, endpoint=True))
            env.reset(seed=seed_i)
            task = env.task_reward
            raw = observe(env, device)
            state = policy.prepare_observation(raw)
            start = peak = task.progress
            closest = distance_mm(env)
            total = 0.
            positive = negative = 0
            labels, metrics = [], []
            while step < steps:
                step += 1
                action = policy.select_action(state)
                previous_cost = task.abnormal_cost
                _, reward, terminal, truncated, _ = env.step(action[0].cpu().numpy())
                done = terminal or truncated
                labels.append((task.progress, task.abnormal_cost - previous_cost))
                total += reward
                positive += int(reward > 0)
                negative += int(reward < 0)
                peak = max(peak, task.progress)
                closest = min(closest, distance_mm(env))
                next_raw = observe(env, device)
                errors = replay.append(raw, action, reward, next_raw, done, last=step == steps)
                if errors is not None:
                    bank.add(replay.episodes[-1], labels)
                    if replay.updates >= warmup_episodes and len(replay) >= batch_size:
                        current_field = bank.encode(policy.perception, field.references, device)
                if current_field is not None:
                    initial = replay.sample(batch_size, vision_chunk=64)["state"]
                    metrics.append(update_actor(policy, optimizer, initial, current_field, field))
                    updates += 1
                if done or step == steps:
                    break
                if save_every and step % save_every == 0:
                    checkpoint(step)
                raw = next_raw
                state = policy.prepare_observation(raw, state, action)

            if task.end_reason == "success":
                pool.add(seed_i)
            seen = task._last_seen is not None
            row = dict(step=step, episode_id=episode, episode_step=env.current_step, scene_seed=seed_i,
                       success_replay=review, target=env.target_color, reward=reward, total_reward=total,
                       end_progress=task.progress, abnormal_cost=task.abnormal_cost, seen=seen,
                       end_visible=task._last_seen == env.current_step, min_mm=closest, end_mm=distance_mm(env),
                       lifted=task.lifted, end_reason=task.end_reason or "budget", buffer_size=len(replay),
                       updates=updates, wall_seconds=round(time.monotonic() - started, 6), start_progress=start,
                       peak_progress=peak, positive_steps=positive, negative_steps=negative, episode_limit=env.max_steps,
                       curriculum_stage=schedule.stage, phase="joint" if metrics else "world_warmup",
                       world_updates=replay.updates, world_loss=errors[0] + errors[1] + errors[4])
            row.update(zip(WORLD_METRICS, errors, strict=True))
            if metrics:
                row.update(zip(ACTOR_METRICS, torch.stack(metrics).mean(0).tolist(), strict=True))
            writer.writerow(row)
            log.flush()
            report = schedule.record(end_reason=row["end_reason"], replay=review, seen=seen, end_progress=task.progress,
                                     peak_progress=peak, lifted=task.lifted)
            if report:
                with (out / "curriculum.jsonl").open("a") as history:
                    history.write(json.dumps(dict(step=step, episode_id=episode, **report)) + "\n")
            if (report and report["next_stage"] != report["stage"]) or (save_every and step % save_every == 0 and step < steps):
                checkpoint(step)
    policy.save_pretrained(out)
    return policy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="使用新目录或空目录")
    parser.add_argument("--steps", type=int, default=1_000_000)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--world-model", type=Path, help="可选的独立预训练 perception.safetensors")
    parser.add_argument("--warmup-episodes", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--buffer-capacity", type=int, default=10_000)
    parser.add_argument("--save-every", type=int, default=10_000)
    parser.add_argument("--actor-lr", type=float, default=3e-5)
    parser.add_argument("--success-replay-rate", type=float, default=0.2)
    parser.add_argument("--long-transport", action=argparse.BooleanOptionalAction, default=True)
    for name, default in asdict(DEFAULT_FIELD).items():
        parser.add_argument("--" + name.replace("_", "-"), type=type(default), default=default)
    args = vars(parser.parse_args())
    config = FieldConfig(**{name: args.pop(name) for name in asdict(DEFAULT_FIELD)})
    train(**args, field=config)


if __name__ == "__main__":
    main()
