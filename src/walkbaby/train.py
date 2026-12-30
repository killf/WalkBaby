"""用 SAC 训练 ACT 视觉策略。每次执行一个动作，每局默认随机采样开局 1～5 秒。"""
import argparse
import copy
import csv
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from lerobot.rl import ReplayBuffer
from lerobot.rl import SACAlgorithm
from lerobot.rl import SACAlgorithmConfig
from lerobot.rl.buffer import random_shift
from safetensors.torch import save_file

from walkbaby.critic_warmup import CriticWarmup
from walkbaby.critic_warmup import WarmupConfig
from walkbaby.critic_warmup import restore_copy
from walkbaby.curriculum import Curriculum
from walkbaby.joint_world import JointReplay
from walkbaby.model import ACTSACPolicy
from walkbaby.model import build_policy
from walkbaby.model import load_policy
from walkbaby.rollout import SuccessPool
from walkbaby.rollout import distance_mm
from walkbaby.rollout import observe
from walkbaby.tasks.pick_cube import DEFAULT_DELTA_RAD
from walkbaby.tasks.pick_cube import PickCubeEnv

BUFFER_CAPACITY = 10_000
BATCH_SIZE = 64
HORIZON = 1
DEFAULT_MIN_STEPS = PickCubeEnv.control_hz
DEFAULT_MAX_STEPS = 5 * PickCubeEnv.control_hz


class WorldSAC(SACAlgorithm):
    """策略更新只沿候选动作反传，保持 Critic 及其任务编码器的梯度独立。"""

    def _compute_loss_actor(self, batch):
        obs = batch["state"]
        actions, log_probs, _ = self.policy.actor(obs)
        # 只让策略损失沿动作路径回传，避免通过改变 Q 的任务输入来抬高评分。
        fixed_q = {k: v.detach() for k, v in self.critic_ensemble.named_parameters()}
        q = torch.func.functional_call(self.critic_ensemble, fixed_q, (obs, actions))
        return (self.temperature * log_probs - q.min(dim=0).values).mean()


def make_sac(policy: ACTSACPolicy, temperature_init: float = 0.01) -> SACAlgorithm:
    config = SACAlgorithmConfig.from_policy_config(policy.config)
    # 净分差不折扣，避免系统性地偏好早得分、晚扣分。
    config.discount = 1.0
    config.temperature_init = temperature_init
    config.actor_lr = 3e-5
    algorithm_type = WorldSAC if policy.config.use_world_model else SACAlgorithm
    algorithm = algorithm_type(policy=policy, config=config)
    # LeRobot 0.7.1 的目标 Q 网络默认引用在线编码器。隔离副本后整网都按 EMA 更新。
    algorithm.critic_target.encoder = copy.deepcopy(algorithm.critic_ensemble.encoder)
    algorithm.critic_target.requires_grad_(False)
    algorithm.make_optimizers_and_scheduler()
    return algorithm


def save_weights(algorithm: SACAlgorithm, path: Path):
    algorithm.policy.save_pretrained(path)
    # LeRobot 默认排除编码器，独立的目标编码器需额外保存。
    tensors = algorithm.state_dict()
    tensors.update({f"critic_target.encoder.{k}": v for k, v in algorithm.critic_target.encoder.state_dict().items()})
    save_file(tensors, path / "critic.safetensors")


def previous_run(source: Path, schedule: Curriculum | None) -> tuple[int, float]:
    """读取已完成训练的步数和熵温度。新一轮从原阶段重新分组。"""
    config = json.loads((source / "sac.json").read_text())
    with (source / "progress.csv").open() as log:
        last = None
        for row in csv.DictReader(log):
            last = row
    if not last or int(last["step"]) != config["steps"]:
        raise ValueError("初始策略必须来自已完成的训练目录")
    if schedule is not None:
        if config.get("curriculum") != schedule.config():
            raise ValueError("初始策略的课程配置不匹配")
        schedule.stage = int(last["curriculum_stage"])
        history = source / "curriculum.jsonl"
        if history.exists():
            # 最后一局也可能刚好晋级，此时 CSV 仍是旧阶段。
            schedule.stage = json.loads(history.read_text().splitlines()[-1])["next_stage"]
        if not 1 <= schedule.stage <= len(schedule.stages):
            raise ValueError("无效的课程阶段")
    temperature = float(last["temperature"])
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("无效的熵温度")
    return config.get("initial_steps", 0) + config["steps"], temperature


def train(steps: int, device: str, out: Path, seed: int = 0, *, min_steps: int | None = None, max_steps: int | None = None,
          batch_size: int = BATCH_SIZE, buffer_capacity: int = BUFFER_CAPACITY, save_every: int = 0,
          reward_mode: str = "sparse", success_replay_rate: float = 0.2,
          success_pool: Path | None = None, curriculum: bool = False, init_from: Path | None = None,
          critic_warmup: bool = False, q1_checkpoint: Path | None = None,
          world_model: Path | None = None, joint_world: bool | None = None, long_transport: bool = False,
          delta_rad: float | None = None) -> ACTSACPolicy:
    if world_model is not None and init_from is not None:
        raise ValueError("--init-from 使用存档内的感知权重，不能同时指定 --world-model")
    if q1_checkpoint is not None and not critic_warmup:
        raise ValueError("--q1-checkpoint 需要 --critic-warmup")
    if critic_warmup and init_from is None:
        raise ValueError("--critic-warmup 需要 --init-from 指定已训练策略")
    if long_transport and not curriculum:
        raise ValueError("--long-transport 需要 --curriculum")
    schedule = Curriculum(long_transport=long_transport) if curriculum else None
    if schedule is not None:
        if min_steps is not None or max_steps is not None:
            raise ValueError("--curriculum 不能与 --min-steps 或 --max-steps 同时指定")
        min_steps, max_steps = schedule.stages[0].min_steps, schedule.stages[-1].max_steps
    # 兼容 V7 的固定窗口命令。单独指定 --max-steps 时沿用该长度。
    if min_steps is None:
        min_steps = DEFAULT_MIN_STEPS if max_steps is None else max_steps
    if max_steps is None:
        max_steps = DEFAULT_MAX_STEPS
    if not 1 <= min_steps <= max_steps:
        raise ValueError("必须满足 1 <= min_steps <= max_steps")
    if min(steps, batch_size) < 1 or save_every < 0:
        raise ValueError("steps、batch_size 必须为正，save_every 必须非负")
    if buffer_capacity < batch_size:
        raise ValueError("buffer_capacity 不能小于 batch_size")
    if not 0 <= success_replay_rate <= 1:
        raise ValueError("成功复习比例须在 [0, 1] 内")
    out.mkdir(parents=True, exist_ok=True)
    if any((out / name).exists() for name in ("progress.csv", "model.safetensors", "config.json", "sac.json",
                                              "checkpoints", "success_pool.json", "curriculum.jsonl")):
        raise FileExistsError(f"{out} 已有训练结果，请指定新的 --out")

    torch.manual_seed(seed)
    np.random.seed(seed)
    if init_from is not None:
        initial_steps, temperature = previous_run(init_from, schedule)
        policy = load_policy(init_from, device)
        if delta_rad is not None and delta_rad != policy.config.delta_rad:
            raise ValueError("--delta-rad 与初始策略的动作尺度不匹配")
        if policy.config.chunk_size != HORIZON:
            raise ValueError("初始策略的动作预测长度不匹配")
        if success_pool is None:
            success_pool = init_from / "success_pool.json"
    # 场景沿用 V7 的第一个随机流，抽取时长不会改变场景序列。
    scene_stream, duration_stream = np.random.SeedSequence(seed).spawn(2)
    scenes = np.random.default_rng(scene_stream)
    durations = np.random.default_rng(duration_stream)
    pool = SuccessPool(out, seed, success_replay_rate, success_pool)
    scene_seed, replay = pool.choose(seed)
    with PickCubeEnv(height=96, width=128, reward_mode=reward_mode, max_steps=max_steps) as env, (out / "progress.csv").open("x", newline="") as log:
        def reset_episode(layout_seed: int):
            # 每次重置只抽一次，成功池复习同一布局时也重新抽取。时长不进入观测。
            low, high = min_steps, max_steps
            if schedule is not None:
                low, high = schedule.current.min_steps, schedule.current.max_steps
            env.max_steps = int(durations.integers(low, high, endpoint=True))
            env.reset(seed=layout_seed)
            return observe(env, device)

        state = reset_episode(scene_seed)
        shape = {key: tuple(value.shape[1:]) for key, value in state.items()}
        if init_from is None:
            policy = build_policy(shape, env.action_space.shape[0], device, chunk_size=HORIZON,
                                  world_model=world_model, joint_world=bool(joint_world), delta_rad=delta_rad)
            algorithm = make_sac(policy)
        else:
            if ({k: tuple(v.shape) for k, v in policy.config.input_features.items()} != shape
                    or tuple(policy.config.output_features["action"].shape) != env.action_space.shape):
                raise ValueError("初始策略的输入或输出形状不匹配")
            algorithm = make_sac(policy, temperature)
            if q1_checkpoint is not None:
                initial_steps += restore_copy(algorithm, q1_checkpoint, init_from)
            save_weights(algorithm, out / "checkpoints" / "0")
        env.delta_rad = policy.config.delta_rad
        if joint_world is None:
            joint_world = policy.config.latent_inputs
        if joint_world and not policy.config.latent_inputs:
            raise ValueError("联合训练需要带关节和动作编码器的世界模型")
        policy.train()
        raw_state = state
        state = policy.prepare_observation(raw_state)
        capacity = min(steps, buffer_capacity)
        world_columns = []
        replay_columns = []
        if joint_world:
            buffer = JointReplay(policy.perception, capacity, device, seed)
            world_columns = ["world_updates", "world_loss", "world_visual_mse", "world_joint_mse",
                             "world_repeat_visual_mse", "world_repeat_joint_mse", "world_spread_penalty",
                             "visual_std", "joint_std", "action_std"]
            replay_columns = ["replay_episodes", "replay_max_return", "positive_reward", "negative_reward"]
        else:
            buffer = ReplayBuffer(capacity=capacity, device=device, storage_device="cpu",
                                  state_keys=list(state), image_augmentation_function=random_shift,
                                  use_drq=not policy.config.use_world_model)
        config = algorithm.config
        settings = dict(algorithm="sac", device=device, seed=seed, steps=steps, sampling_mode="initial_only",
                        horizon=HORIZON, control_hz=env.control_hz, delta_rad=env.delta_rad, reward_mode=reward_mode,
                        rollout_distribution="fixed" if min_steps == max_steps else "uniform_integer",
                        rollout_min_steps=min_steps, rollout_max_steps=max_steps,
                        rollout_min_seconds=min_steps / env.control_hz, rollout_max_seconds=max_steps / env.control_hz,
                        reward_version="sparse_v7", step_reward="milestone_delta_minus_incidents",
                        batch_size=batch_size, buffer_capacity=buffer.capacity, save_every=save_every,
                        success_replay_rate=success_replay_rate, discount=config.discount,
                        actor_lr=config.actor_lr, critic_lr=config.critic_lr, temperature_lr=config.temperature_lr,
                        temperature_init=config.temperature_init, target_entropy=algorithm.target_entropy,
                        num_critics=config.num_critics, tau=config.critic_target_update_weight)
        if policy.config.use_world_model:
            origin = "embedded" if init_from else "random"
            settings.update(perception="joint_world" if joint_world else "frozen_world",
                            world_model=str(world_model.resolve()) if world_model else origin,
                            replay="raw_episodes" if joint_world else "encoded_observations",
                            image_augmentation=False, shared_task_encoder=False)
            if joint_world:
                settings.update(world_lr=buffer.world_lr, encoder_lr=buffer.encoder_lr,
                                world_updates_per_episode=1, replay_group_size=buffer.group_size,
                                replay_positive_fraction=buffer.top_fraction,
                                replay_negative_fraction=buffer.top_fraction,
                                replay_recent_fraction=1 - 2 * buffer.top_fraction,
                                replay_rank_by={"positive_reward": "desc", "negative_reward": "asc"})
        if schedule is not None:
            settings["curriculum"] = schedule.config()
            settings["rollout_distribution"] = "uniform_integer_per_stage"
        elif min_steps == max_steps:
            settings.update(rollout_steps=max_steps, rollout_seconds=max_steps / env.control_hz)
        if success_pool is not None:
            settings["success_pool"] = str(success_pool.resolve())
        if init_from is not None:
            settings.update(init_from=str(init_from.resolve()), initial_steps=initial_steps,
                            initial_stage=schedule.stage if schedule else None,
                            initialization="policy_and_temperature")
        warmup = None
        if critic_warmup:
            warmup_config = WarmupConfig()
            settings["critic_warmup"] = asdict(warmup_config)
            settings["warmup_method"] = "mc_q1_then_independent_twins"
            if q1_checkpoint is not None:
                settings.update(q1_checkpoint=str(q1_checkpoint.resolve()), initialization="verified_q1_copy")
        (out / "sac.json").write_text(json.dumps(settings, indent=2) + "\n")
        if critic_warmup:
            low, high = (schedule.current.min_steps, schedule.current.max_steps) if schedule else (min_steps, max_steps)
            warmup = CriticWarmup(algorithm, out, low, high, warmup_config, copied=q1_checkpoint is not None)

        writer = csv.writer(log)
        writer.writerow(["step", "episode_id", "episode_step", "scene_seed", "success_replay", "target",
                         "reward", "total_reward", "end_progress", "abnormal_cost",
                         "seen", "end_visible", "min_mm", "end_mm", "lifted", "end_reason",
                         "buffer_size", "updates", "actor_loss", "critic_loss", "temperature", "wall_seconds",
                         "start_progress", "peak_progress", "positive_steps", "negative_steps", "episode_limit",
                         "curriculum_stage", "phase", *world_columns, *replay_columns])
        episode, updates = 1, 0
        mc_rewards = []
        episode_return = 0.0
        start_progress = peak_progress = env.task_reward.progress
        positive_steps = negative_steps = 0
        closest = distance_mm(env)
        started = time.monotonic()
        for step in range(1, steps + 1):
            action = warmup.act(state) if warmup is not None else policy.select_action(state)
            _, reward, terminated, truncated, _ = env.step(action[0].cpu().numpy())
            task = env.task_reward
            episode_return += reward
            peak_progress = max(peak_progress, task.progress)
            positive_steps += int(reward > 0)
            negative_steps += int(reward < 0)
            raw_next = observe(env, device)
            next_state = policy.prepare_observation(raw_next, state, action)
            distance = distance_mm(env)
            closest = min(closest, distance)
            # 本局采样窗口就是任务时限。到达时限后不再自举。
            done = terminated or truncated
            if joint_world:
                world_errors = buffer.append(raw_state, action, reward, raw_next, done,
                                             last=step == steps, learn=warmup is None)
            else:
                buffer.add(state=state, action=action, reward=reward, next_state=next_state,
                           done=done, truncated=truncated)
            losses = {}
            if warmup is not None:
                mc_rewards.append(reward)
                if done:
                    loss = warmup.finish_episode(mc_rewards, step, batch_size)
                    mc_rewards.clear()
                    updates = warmup.updates
                    if loss is not None:
                        losses["loss_critic"] = loss
            elif len(buffer) >= batch_size:
                batch = buffer.sample(batch_size)
                stats = algorithm.update(iter([batch]))
                if not all(math.isfinite(x) for x in (*stats.losses.values(), *stats.grad_norms.values(), algorithm.temperature)):
                    raise FloatingPointError(f"第 {step} 步 SAC 更新出现非有限值")
                losses = stats.losses
                updates += 1

            if task.end_reason == "success":
                pool.add(scene_seed)
            promoted = False
            phase_change = False
            if done or step == steps:
                world_values = []
                if joint_world:
                    if world_errors is None:
                        world_values = [buffer.updates] + [None] * (len(world_columns) - 1)
                    else:
                        loss = world_errors[0] + world_errors[1] + world_errors[4]
                        world_values = [buffer.updates, loss, *world_errors]
                    latest = buffer.episodes[-1]
                    world_values.extend([len(buffer.episodes), max(ep.total_reward for ep in buffer.episodes),
                                         latest.positive_reward, latest.negative_reward])
                writer.writerow([step, episode, env.current_step, scene_seed, replay, env.target_color, reward,
                                 episode_return, task.progress, task.abnormal_cost,
                                 task._last_seen is not None, task._last_seen == env.current_step,
                                 closest, distance, task.lifted, task.end_reason or "budget", len(buffer), updates,
                                 losses.get("loss_actor"), losses.get("loss_critic"), algorithm.temperature,
                                 round(time.monotonic() - started, 6), start_progress, peak_progress,
                                 positive_steps, negative_steps, env.max_steps, schedule.stage if schedule else None,
                                 warmup.phase if warmup is not None else "joint", *world_values])
                log.flush()
                if warmup is not None and warmup.ready and done:
                    phase_change = True
                    if warmup.advance(step):
                        warmup = None
                        print(f"第 {step} 步双 Q 验证通过，下一回合开始联合训练", flush=True)
                    else:
                        print(f"第 {step} 步 Q1 验证通过，已复制给 Q2，下一回合开始独立校准", flush=True)
                elif warmup is None and schedule is not None and done:
                    report = schedule.record(end_reason=task.end_reason, replay=replay, seen=task._last_seen is not None,
                                             end_progress=task.progress, peak_progress=peak_progress, lifted=task.lifted)
                    if report is not None:
                        promoted = report["next_stage"] != report["stage"]
                        with (out / "curriculum.jsonl").open("a") as history:
                            history.write(json.dumps(dict(step=step, episode_id=episode, **report)) + "\n")
            if promoted or phase_change or (save_every and step % save_every == 0 and step < steps):
                checkpoint = out / "checkpoints" / str(step)
                save_weights(algorithm, checkpoint)
                (checkpoint / "success_pool.json").write_bytes(pool.path.read_bytes())
            raw_state, state = raw_next, next_state
            if done and step < steps:
                scene_seed, replay = pool.choose(int(scenes.integers(2**32, 2**63)))
                policy.reset()
                raw_state = reset_episode(scene_seed)
                state = policy.prepare_observation(raw_state)
                closest = distance_mm(env)
                episode_return = 0.0
                start_progress = peak_progress = env.task_reward.progress
                positive_steps = negative_steps = 0
                episode += 1

    save_weights(algorithm, out)
    return policy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=1_000_000)
    parser.add_argument("--out", type=Path, default=Path("logs/sac"))
    parser.add_argument("--delta-rad", type=float, help=f"每关节每步最大目标增量（弧度），从零训练默认 {DEFAULT_DELTA_RAD}，加载时沿用存档")
    parser.add_argument("--init-from", type=Path, help="从已完成训练目录加载策略、熵温度和成功池，--steps 为新增步数")
    parser.add_argument("--world-model", type=Path, help="加载预训练的 perception.safetensors，新版默认联合训练")
    parser.add_argument("--joint-world", action=argparse.BooleanOptionalAction, default=None,
                        help="从零或已有权重联合训练世界模型和 SAC，--no-joint-world 可冻结已有世界模型")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--critic-warmup", action="store_true", help="蒙特卡洛预训练 Q1，复制到 Q2 并独立校准后联合更新")
    parser.add_argument("--q1-checkpoint", type=Path, help="从已通过 Q1 验证的复制点开始独立校准")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--curriculum", action="store_true", help="使用 V9 四阶段采样，达标后自动延长每局时限")
    parser.add_argument("--long-transport", action="store_true", help="配合 --curriculum 将第四阶段延长到 100～250 步")
    parser.add_argument("--min-steps", type=int, help="随机窗口下限，默认 25 步")
    parser.add_argument("--max-steps", type=int, help="随机窗口上限，默认 125 步。单独指定此参数时使用固定窗口")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--buffer-capacity", type=int, default=BUFFER_CAPACITY)
    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument("--reward-mode", choices=("sparse",), default="sparse", help="V7 里程碑奖励")
    parser.add_argument("--success-replay-rate", type=float, default=0.2)
    parser.add_argument("--success-pool", type=Path)
    train(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
