"""按回合学习动力学；SAC 从原始轨迹按当前权重重算特征和记忆。"""
from collections import deque
from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from walkbaby.model import IMAGE
from walkbaby.model import STATE
from walkbaby.model import TASK
from walkbaby.pretrain_world import Episode
from walkbaby.pretrain_world import TargetEncoders
from walkbaby.pretrain_world import world_epoch
from walkbaby.world import JOINT
from walkbaby.world import MEMORY
from walkbaby.world import VISUAL


@dataclass
class Trajectory(Episode):
    goal: torch.Tensor
    rewards: torch.Tensor
    terminal: bool


class JointReplay:
    """保留整局原始数据。只在回合边界改变编码器，同一局使用一致的记忆。"""

    encoder_lr = 1e-5
    world_lr = 1e-4
    group_size = 8

    def __init__(self, model, capacity, device, seed):
        self.model = model
        self.capacity = capacity
        self.device = device
        self.rng = np.random.default_rng(seed)
        self.episodes = deque()
        self.size = 0
        self.pending = []
        self.updates = 0
        self.target = TargetEncoders(model)
        self.optimizer = torch.optim.Adam([
            {"params": model.world.parameters(), "lr": self.world_lr},
            {"params": [*model.vision.parameters(), *model.joint.parameters(), *model.action.parameters()],
             "lr": self.encoder_lr},
        ])

    def __len__(self):
        return min(self.size, self.capacity)

    def append(self, raw, action, reward, next_raw, done, *, last=False, learn=True):
        self.pending.append((raw, action, reward))
        if not done and not last:
            return None
        observations, actions, rewards = zip(*self.pending, strict=True)
        frames = (*observations, next_raw)
        episode = Trajectory(
            images=torch.cat([o[IMAGE] for o in frames]).mul(255).round().byte().cpu(),
            joints=torch.cat([o[STATE] for o in frames]).cpu(),
            actions=torch.cat(actions).detach().cpu(),
            goal=raw[TASK][0].cpu(), rewards=torch.tensor(rewards, dtype=torch.float32), terminal=done,
        )
        self.pending.clear()
        # 最新回合始终参与学习，同时复习一个历史回合。
        batch = [episode]
        if self.episodes:
            batch.append(self.episodes[self.rng.integers(len(self.episodes))])
        self.episodes.append(episode)
        self.size += len(actions)
        # 最旧一局的前缀仅用于恢复记忆，不能把历史中间帧当作初始状态。
        while self.size - len(self.episodes[0].actions) >= self.capacity:
            self.size -= len(self.episodes.popleft().actions)
        if not learn:
            return None
        self.model.requires_grad_(True)
        try:
            errors = world_epoch(self.model, batch, self.device, self.optimizer, self.target)
            if not np.isfinite(errors).all():
                raise FloatingPointError("世界模型在线训练出现非有限值")
            self.updates += 1
            return errors
        finally:
            self.optimizer.zero_grad(set_to_none=True)
            self.model.eval().requires_grad_(False)

    @torch.no_grad()
    def sample(self, batch_size, *, vision_chunk=None):
        # 每组先按有效步数选一局，再在局内均匀抽样。每条转移的边缘概率相同。
        lengths = np.array([len(ep.actions) for ep in self.episodes])
        skip = self.size - len(self)
        lengths[0] -= skip
        groups = (batch_size + self.group_size - 1) // self.group_size
        picks = self.rng.choice(len(lengths), size=groups, p=lengths / len(self))
        indices, rows = np.unique(picks, return_inverse=True)
        episodes = [self.episodes[i] for i in indices]
        rows = rows.repeat(self.group_size)[:batch_size]
        steps = self.rng.integers(lengths[indices[rows]]) + (indices[rows] == 0) * skip
        return encode_batch(self.model, episodes, rows, steps, self.device, vision_chunk=vision_chunk)


@torch.no_grad()
def encode_batch(model, episodes, rows, steps, device, *, vision_chunk=None):
    """一次前向计算已选序列，当前与下一帧共用同一组权重，GRU 只读取过去。"""
    def pad(key):
        return pad_sequence([getattr(ep, key) for ep in episodes], batch_first=True).to(device)

    images = pad("images")
    joints = model.joint(pad("joints"))
    actions = pad("actions")
    previous = F.pad(model.action(actions), (0, 0, 1, 0))
    frames = images.flatten(0, 1)
    if vision_chunk is None:
        features = model.vision(frames.float() / 255)
    else:
        # 限制并行训练的显存峰值。分块只用于逐帧 CNN，GRU 仍按完整轨迹计算。
        features = torch.cat([model.vision(x.float() / 255) for x in frames.split(vision_chunk)])
    visual = features.unflatten(0, images.shape[:2])
    memory = model.world.observe(visual, joints, previous)
    row = torch.as_tensor(rows, device=device)
    t = torch.as_tensor(steps, device=device)
    goals = torch.stack([ep.goal for ep in episodes]).to(device)[row]
    ends = torch.tensor([len(ep.actions) - 1 if ep.terminal else -1 for ep in episodes], device=device)

    def state(index):
        return {VISUAL: visual[row, index], JOINT: joints[row, index], MEMORY: memory[row, index], TASK: goals}

    return dict(state=state(t), next_state=state(t + 1), action=actions[row, t],
                reward=pad("rewards")[row, t], done=(t == ends[row]).float())
