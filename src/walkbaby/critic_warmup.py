"""冻结 ACT，用完整轨迹的蒙特卡洛软回报训练 Q1，再独立校准双 Q。"""
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from lerobot.rl import SACAlgorithm
from safetensors.torch import load_file

from walkbaby.rollout import observe
from walkbaby.tasks.pick_cube import PickCubeEnv


@dataclass(frozen=True)
class WarmupConfig:
    episodes: int = 64
    first_seed: int = 2_000_000
    q1_samples: int = 4096
    new_samples: int = 1024
    capacity: int = 10000
    epochs_per_round: int = 10
    min_epochs: int = 4
    q1_finetune_lr: float = 3e-5
    calibration_lr: float = 1e-5
    max_relative_rmse_change: float = 0.05
    max_q_drift: float = 0.05
    required_blocks: int = 2


def soft_returns(rewards, log_probs, alpha, discount):
    """Q(s_t,a_t) 从下一步开始计入熵，与 SAC 的 TD 目标一致。"""
    returns = rewards.clone()
    for i in range(len(rewards) - 2, -1, -1):
        returns[i] += discount * (returns[i + 1] - alpha * log_probs[i + 1])
    return returns


@torch.no_grad()
def validation_data(sac, config, low, high):
    # 共享编码器在预训练期间不变，只缓存验证输入特征，不向经验池写入。
    device = sac.policy.config.device
    rng = np.random.default_rng(config.first_seed)
    features, returns = [], []
    with PickCubeEnv(height=96, width=128, delta_rad=sac.policy.config.delta_rad) as env:
        for seed in range(config.first_seed, config.first_seed + config.episodes):
            env.max_steps = int(rng.integers(low, high, endpoint=True))
            env.reset(seed=seed)
            rewards, log_probs = [], []
            state = action = None
            while True:
                state = sac.policy.prepare_observation(observe(env, device), state, action)
                action, log_prob, _ = sac.policy.actor(state)
                features.append(torch.cat((sac.critic_ensemble.encoder(state), action), dim=1))
                _, reward, terminated, truncated, _ = env.step(action[0].cpu().numpy())
                rewards.append(reward)
                log_probs.append(log_prob)
                if terminated or truncated:
                    break
            returns.append(soft_returns(torch.tensor(rewards, dtype=torch.float32), torch.cat(log_probs).cpu(),
                                        sac.temperature, sac.config.discount))
    return torch.cat(features), torch.cat(returns).to(device)


def _policy_weights(path: Path):
    """统一新旧存档的任务参数键，保留 Actor 和 Critic 两侧的一致性检查。"""
    weights = load_file(path / "model.safetensors")
    if json.loads((path / "config.json").read_text()).get("shared_task_encoder"):
        weights.update({key.replace("actor.encoder.goal.", "encoder_critic.goal."): value
                        for key, value in weights.items() if key.startswith("actor.encoder.goal.")})
    return weights


def restore_copy(sac: SACAlgorithm, checkpoint: Path, source: Path) -> int:
    """只接受已通过 Q1 验证且在线双 Q 完全相同的复制点。"""
    step = int(checkpoint.name)
    history = checkpoint.parent.parent / "critic_validation.jsonl"
    records = [json.loads(line) for line in history.read_text().splitlines()]
    if not any(r["step"] == step and r["phase"] == "mc_q1" and r["ready"] for r in records):
        raise ValueError("指定的检查点没有通过 Q1 验证")
    if json.loads((checkpoint / "config.json").read_text()).get("delta_rad") != sac.policy.config.delta_rad:
        raise ValueError("复制点的动作尺度与初始策略不匹配")
    actor = _policy_weights(checkpoint)
    state = _policy_weights(source)
    if actor.keys() != state.keys() or any(not torch.equal(state[k], v) for k, v in actor.items()):
        raise ValueError("复制点的 ACT 与初始策略不匹配")
    saved = load_file(checkpoint / "critic.safetensors")
    prefix = "critic_ensemble.critics."
    heads = {k.removeprefix(prefix): v for k, v in saved.items() if k.startswith(prefix)}
    sac.critic_ensemble.critics.load_state_dict(heads, strict=True)
    if any(not torch.equal(v, heads[k.replace("0.", "1.", 1)]) for k, v in heads.items() if k.startswith("0.")):
        raise ValueError("检查点中的 Q2 不是 Q1 的精确副本")
    sac.critic_target.load_state_dict(sac.critic_ensemble.state_dict())
    return step


class CriticWarmup:
    def __init__(self, sac: SACAlgorithm, out: Path, low: int, high: int, config: WarmupConfig, *, copied=False):
        self.sac, self.config = sac, config
        self.history = out / "critic_validation.jsonl"
        self.trainable = [p for p in sac.policy.parameters() if p.requires_grad]
        sac.policy.eval().requires_grad_(False)
        sac.log_alpha.requires_grad_(False)
        self.features, self.returns = validation_data(sac, config, low, high)
        self.phase = "mc_twin" if copied else "mc_q1"
        self.heads = sac.critic_ensemble.critics
        if copied:
            self.optimizer = torch.optim.Adam(self.heads.parameters(), lr=config.calibration_lr)
        else:
            self.heads[1].requires_grad_(False)
            self.optimizer = torch.optim.Adam(self.heads[0].parameters(), lr=sac.config.critic_lr)
        self.inputs = self.labels = None
        self.pending = []
        self.collected = self.updates = self.epochs = self.streak = 0
        self.previous = None
        self.ready = False
        self.check(0)

    @torch.no_grad()
    def act(self, state):
        # 记录实际采样的动作及其对数概率，计算标签时不能再采样一次。
        action, log_prob, _ = self.sac.policy.actor(state)
        features = torch.cat((self.sac.critic_ensemble.encoder(state), action), dim=1)
        self.pending.append((features, log_prob))
        return action

    def finish_episode(self, rewards, step, batch_size):
        """只在完整回合结束时调用，绝不从下一状态的 Q 值引导目标。"""
        features, log_probs = zip(*self.pending, strict=True)
        self.pending.clear()
        if len(features) != len(rewards):
            raise ValueError("动作和奖励数量不匹配")
        x = torch.cat(features)
        y = soft_returns(torch.tensor(rewards, dtype=torch.float32), torch.cat(log_probs).cpu(),
                         self.sac.temperature, self.sac.config.discount).to(x.device)
        if not torch.isfinite(y).all():
            raise FloatingPointError("蒙特卡洛回报出现非有限值")
        cfg = self.config
        self.inputs = (x if self.inputs is None else torch.cat((self.inputs, x)))[-cfg.capacity:]
        self.labels = (y if self.labels is None else torch.cat((self.labels, y)))[-cfg.capacity:]
        self.collected += len(y)
        needed = cfg.q1_samples if self.phase == "mc_q1" and self.epochs == 0 else cfg.new_samples
        if self.collected < needed:
            return None

        self.collected = 0
        # 双 Q 校准每次只用刚收集的完整轨迹，每条样本对每个 Q 只使用一次。
        twin = self.phase == "mc_twin"
        for _ in range(1 if twin else cfg.epochs_per_round):
            self.epochs += 1
            if not twin and self.epochs == cfg.min_epochs:
                for group in self.optimizer.param_groups:
                    group["lr"] = cfg.q1_finetune_lr
            loss = self.fit_epoch(batch_size)
            self.check(step)
            if self.ready:
                break
        if twin:
            self.inputs = self.labels = None
        return loss

    def fit_epoch(self, batch_size):
        # 每个 Q 独立打乱整批轨迹样本。共享编码器不参与反向传播。
        active = self.heads[:1] if self.phase == "mc_q1" else self.heads
        n = len(self.labels)
        batches = [torch.randperm(n, device=self.labels.device).split(batch_size) for _ in active]
        total = torch.zeros((), device=self.labels.device)
        for indices in zip(*batches, strict=True):
            loss = sum(torch.nn.functional.mse_loss(head(self.inputs[idx]).squeeze(-1), self.labels[idx])
                       for head, idx in zip(active, indices, strict=True))
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(active.parameters(), self.sac.config.grad_clip_norm, error_if_nonfinite=True)
            self.optimizer.step()
            self.updates += 1
            total += loss.detach() * len(indices[0])
        return (total / n).item()

    @torch.no_grad()
    def check(self, step):
        cfg = self.config
        active = self.heads[:1] if self.phase == "mc_q1" else self.heads
        pred = torch.stack([head(self.features).squeeze(-1) for head in active])
        error = pred - self.returns
        rmse = error.square().mean(1).sqrt()
        baseline = self.returns.square().mean().sqrt().item()
        if not math.isfinite(baseline) or not torch.isfinite(rmse).all():
            raise FloatingPointError("价值函数验证出现非有限值")
        report = dict(step=step, phase=self.phase, epoch=self.epochs, updates=self.updates,
                      transitions=len(self.returns), zero_rmse=baseline, rmse=rmse.tolist(),
                      bias=error.mean(1).tolist())
        if self.previous is not None:
            prev_pred, prev_rmse = self.previous
            change = (rmse - prev_rmse).abs() / prev_rmse.clamp_min(1e-6)
            drift = (pred - prev_pred).square().mean(1).sqrt()
            stable = (self.epochs >= cfg.min_epochs and (rmse < baseline).all().item()
                      and change.max().item() <= cfg.max_relative_rmse_change
                      and drift.max().item() <= cfg.max_q_drift)
            self.streak = self.streak + 1 if stable else 0
            report.update(relative_change=change.tolist(), q_drift=drift.tolist())
        self.previous = pred, rmse
        self.ready = self.streak >= cfg.required_blocks
        with self.history.open("a") as log:
            log.write(json.dumps(dict(report, streak=self.streak, ready=self.ready)) + "\n")

    def advance(self, step):
        """阶段边界同步目标网络。返回是否已允许联合更新。"""
        if not self.ready:
            raise RuntimeError("当前价值函数尚未稳定")
        if self.phase == "mc_q1":
            self.heads[1].load_state_dict(self.heads[0].state_dict())
            self.heads[1].requires_grad_(True)
            self.sac.critic_target.load_state_dict(self.sac.critic_ensemble.state_dict())
            self.optimizer = torch.optim.Adam(self.heads.parameters(), lr=self.config.calibration_lr)
            self.phase = "mc_twin"
            self.inputs = self.labels = None
            self.collected = 0
            self.epochs = self.streak = 0
            self.ready = False
            self.previous = None
            self.check(step)
            return False

        self.optimizer.zero_grad(set_to_none=True)
        self.sac.critic_target.load_state_dict(self.sac.critic_ensemble.state_dict())
        for p in self.trainable:
            p.requires_grad_(True)
        self.sac.log_alpha.requires_grad_(True)
        self.sac.policy.train()
        return True
