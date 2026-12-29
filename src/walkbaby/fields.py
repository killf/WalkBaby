"""V11 的隐空间场和可微多步预测。只有真实轨迹能提供参考点和进度标签。"""
import math
from collections import deque
from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from walkbaby.model import TASK
from walkbaby.model import FieldACTPolicy
from walkbaby.world import JOINT
from walkbaby.world import MEMORY
from walkbaby.world import VISUAL


@dataclass(frozen=True)
class FieldConfig:
    horizon: int = 3
    references: int = 256
    bandwidth: float = 0.5
    temperature: float = 0.5
    exploration: float = 0.2
    incident_weight: float = 0.25
    mean_penalty: float = 0.001

    def __post_init__(self):
        if min(self.horizon, self.references) < 1:
            raise ValueError("想象长度和参考点数量必须为正")
        if not all(math.isfinite(x) and x > 0 for x in (self.bandwidth, self.temperature)):
            raise ValueError("核宽度和玻尔兹曼温度必须为有限正数")
        if not all(math.isfinite(x) and x >= 0 for x in (self.exploration, self.incident_weight, self.mean_penalty)):
            raise ValueError("探索和惩罚权重必须有限且非负")


def coordinates(visual, joint):
    # 两个模态各占一半，避免 3072 维视觉特征淹没 64 维关节特征。
    return torch.cat((F.normalize(visual.flatten(1)), F.normalize(joint)), dim=1) / math.sqrt(2)


@dataclass
class LatentField:
    centers: torch.Tensor
    goals: torch.Tensor
    progress: torch.Tensor
    incidents: torch.Tensor
    density_count: int

    def evaluate(self, z, goal, config: FieldConfig):
        """输入 [B,D]，输出每条轨迹的吸引势、探索奖励和异常代价。"""
        d2 = z.square().sum(1, keepdim=True) + self.centers.square().sum(1) - 2 * z @ self.centers.T
        kernel = torch.exp(-d2.clamp_min(0) / (2 * config.bandwidth ** 2))
        same = (goal[:, None, :] == self.goals).all(-1)
        positive = same & (self.progress > 0) & (self.incidents == 0)
        logits = (self.progress / config.temperature).masked_fill(~positive, -torch.inf)
        # 没有同色正例时吸引势严格为零，同时保留探索梯度。
        logits = torch.where(positive.any(1, keepdim=True), logits, 0.)
        weights = logits.softmax(1) * positive
        attraction = (weights * self.progress * kernel).sum(1)
        # 有界核密度补量，避免通过把预测推向无穷远获得无限奖励。
        novelty = 1 - kernel[:, :self.density_count].mean(1)
        bad = same & (self.incidents > 0)
        cost = (kernel * bad * self.incidents).sum(1) / bad.sum(1).clamp_min(1)
        return attraction, novelty, cost


class ReferenceBank:
    """引用回放池中动作执行后的原始帧。每次世界模型更新后重新编码选中的参考点。"""

    def __init__(self, capacity, seed):
        self.frames = deque(maxlen=capacity)
        self.rng = np.random.default_rng(seed)

    def add(self, episode, labels):
        if len(labels) != len(episode.actions):
            raise ValueError("参考点标签必须与已执行动作逐步对齐")
        color = tuple(episode.goal.tolist())
        for t, (progress, incident) in enumerate(labels, start=1):
            self.frames.append((episode.images[t], episode.joints[t], color, progress, incident))

    @torch.no_grad()
    def encode(self, model, count, device):
        frames = list(self.frames)
        n = min(count, len(frames))
        indices = self.rng.choice(len(frames), n, replace=False).tolist()
        # 密度仅使用均匀样本。为吸引场和异常场补齐被漏采的稀有里程碑。
        def group(i):
            _, _, color, progress, incident = frames[i]
            return color, -incident if incident else progress

        covered = {group(i) for i in indices}
        missing = {}
        for i, (_, _, _, progress, incident) in enumerate(frames):
            if (progress or incident) and group(i) not in covered:
                missing.setdefault(group(i), []).append(i)
        indices.extend(self.rng.choice(items) for items in missing.values())
        images, joints, colors, progress, incidents = zip(*(frames[i] for i in indices), strict=True)
        # 分块限制显存，保证与 V10 并行时参考点编码的峰值可控。
        pixels = torch.stack(images)
        visual = torch.cat([model.vision(x.to(device).float() / 255) for x in pixels.split(64)])
        joint = model.joint(torch.stack(joints).to(device))
        return LatentField(coordinates(visual, joint), torch.tensor(colors, device=device, dtype=torch.float32),
                           torch.tensor(progress, device=device, dtype=torch.float32),
                           torch.tensor(incidents, device=device, dtype=torch.float32), n)


def imagine(model, state, action):
    """动作 a[t] 同时驱动下一帧预测和 h[t+1]。不能使用 no_grad 的真实观测接口。"""
    encoded = model.action(action)
    visual, joint = model.world.predict(state[MEMORY], encoded, state[VISUAL], state[JOINT])
    # cuDNN 的 eval GRU 不保留反向传播所需数据。仅此处使用原生可微 GRU。
    with torch.backends.cudnn.flags(enabled=False):
        memory = model.world.observe(visual[:, None], joint[:, None], encoded[:, None], state[MEMORY])
    return {VISUAL: visual, JOINT: joint, MEMORY: memory[:, 0], TASK: state[TASK]}


def actor_objective(policy: FieldACTPolicy, state, field: LatentField, config: FieldConfig):
    """闭环想象。末帧取任务势，沿途探索与代价取均值，避免重复收取同一里程碑奖励。"""
    novelty = cost = penalty = 0.
    for _ in range(config.horizon):
        action, mean = policy.sample_action(state)
        state = imagine(policy.perception, state, action)
        attraction, explore, incident = field.evaluate(coordinates(state[VISUAL], state[JOINT]), state[TASK], config)
        novelty = novelty + explore.mean() / config.horizon
        cost = cost + incident.mean() / config.horizon
        penalty = penalty + mean.square().mean() / config.horizon
    score = attraction.mean() + config.exploration * novelty - config.incident_weight * cost - config.mean_penalty * penalty
    return -score, dict(attraction=attraction.mean(), novelty=novelty, incident=cost, mean_square=penalty)
