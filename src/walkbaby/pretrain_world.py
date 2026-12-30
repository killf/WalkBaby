"""用下一步隐状态预测联合预训练视觉、关节、动作编码器与世界模型。"""
import argparse
import copy
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from walkbaby.model import STATE
from walkbaby.model import load_policy
from walkbaby.model import to_tensors
from walkbaby.tasks.pick_cube import DEFAULT_DELTA_RAD
from walkbaby.tasks.pick_cube import PickCubeEnv
from walkbaby.world import Perception


@dataclass
class Episode:
    images: torch.Tensor
    joints: torch.Tensor
    actions: torch.Tensor


@torch.no_grad()
def collect(env, seed, policy=None):
    """每条序列保留真实末帧。混合旧策略和随机动作，覆盖失败与非目标场景。"""
    rng = np.random.default_rng(seed)
    env.reset(seed=seed)
    images, joints, actions = [], [], []
    done = False
    state = previous = None
    while True:
        rgb = env.render()
        obs = to_tensors(env._observe(), rgb, env.target_color, "cpu")
        images.append(torch.from_numpy(rgb.copy()))
        joints.append(obs[STATE][0])
        if done:
            break
        if policy is not None:
            device = policy.config.device
            state = policy.prepare_observation({k: v.to(device) for k, v in obs.items()}, state, previous)
            action = policy.select_action(state)
            previous = action
            action = action[0].cpu()
        else:
            # 混合缓动和突变，避免数据只包含一种运动速度。
            if not actions or rng.random() < 0.25:
                target = torch.from_numpy(rng.uniform(-1, 1, 6).astype(np.float32))
            action = torch.lerp(actions[-1], target, 0.35) if actions else target
        actions.append(action)
        _, _, terminated, truncated, _ = env.step(action.numpy())
        done = terminated or truncated
    return Episode(torch.stack(images).permute(0, 3, 1, 2), torch.stack(joints), torch.stack(actions))


class TargetEncoders(nn.Module):
    """只有未来观测用慢更新副本，未来动作不参与目标构造。"""

    def __init__(self, model):
        super().__init__()
        self.vision = copy.deepcopy(model.vision)
        self.joint = copy.deepcopy(model.joint)
        self.eval().requires_grad_(False)

    @torch.no_grad()
    def update(self, model, rate=0.02):
        for name, target in self.named_parameters():
            target.lerp_(model.get_parameter(name), rate)


def spread(x):
    """每个通道在不同真实样本间的标准差，静态空间纹理不计为变化。"""
    variance = x.var(dim=0, correction=0).reshape(x.size(1), -1).mean(1)
    return (variance + 1e-6).sqrt()


def dynamics_errors(model, episodes, device, target=None):
    """当前观测走在线分支，下一帧只作监督。遮罩剔除各局填充，保留真实终止帧。"""
    images, joints, actions = (pad_sequence([getattr(ep, key) for ep in episodes], batch_first=True).to(device)
                               for key in ("images", "joints", "actions"))
    lengths = torch.tensor([len(ep.actions) for ep in episodes], device=device)
    valid = torch.arange(actions.size(1), device=device)[None, :] < lengths[:, None]
    visual = model.vision(images[:, :-1][valid].float() / 255)
    joint = model.joint(joints[:, :-1][valid])
    action = model.action(actions)
    previous = F.pad(action[:, :-1], (0, 0, 1, 0))
    # GRU 从每条轨迹的开头单向计算，当前动作只进入预测头和下一时刻的记忆。
    def padded(features):
        result = features.new_zeros(*valid.shape, *features.shape[1:])
        result[valid] = features
        return result

    memory = model.world.observe(padded(visual), padded(joint), previous)
    predicted_v, predicted_j = model.world.predict(memory[valid], action[valid], visual, joint)
    # 验证时用同一个待导出的编码器定义当前和下一步的坐标系。
    teacher = model if target is None else target
    with torch.no_grad():
        next_v = teacher.vision(images[:, 1:][valid].float() / 255)
        next_j = teacher.joint(joints[:, 1:][valid])
    spreads = [spread(x) for x in (visual, joint, action[valid])]
    penalty = sum(F.relu(0.2 - std).mean() for std in spreads)
    return torch.stack((F.mse_loss(predicted_v, next_v), F.mse_loss(predicted_j, next_j),
                        F.mse_loss(visual.detach(), next_v), F.mse_loss(joint.detach(), next_j),
                        penalty, *(std.mean() for std in spreads)))


def world_epoch(model, episodes, device, optimizer=None, target=None):
    if (optimizer is None) != (target is None):
        raise ValueError("训练时需同时提供优化器和目标编码器")
    model.train(optimizer is not None)
    order = torch.randperm(len(episodes)) if optimizer else torch.arange(len(episodes))
    total = torch.zeros(8, device=device)
    count = 0
    for indices in order.split(2):
        batch = [episodes[i] for i in indices.tolist()]
        n = sum(len(ep.actions) for ep in batch)
        with torch.set_grad_enabled(optimizer is not None):
            errors = dynamics_errors(model, batch, device, target)
            if optimizer:
                optimizer.zero_grad(set_to_none=True)
                loss = errors[0] + errors[1] + errors[4]
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
                target.update(model)
        total += errors.detach() * n
        count += n
    return (total / count).tolist()


def pretrain(out: Path, device="cpu", seed=4_000_000, episodes=128, validation=16,
             max_steps=50, world_epochs=30, policy_path: Path | None = None,
             vision_from: Path | None = None, delta_rad: float | None = None):
    if min(episodes, validation, max_steps, world_epochs) < 1:
        raise ValueError("训练和验证的回合数、步数、轮数必须为正")
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(seed)
    policy = load_policy(policy_path, device).eval() if policy_path else None
    if policy and policy.config.chunk_size != 1:
        raise ValueError("采样策略必须是单步模型")
    if policy is not None:
        if delta_rad is not None and delta_rad != policy.config.delta_rad:
            raise ValueError("--delta-rad 与采样策略的动作尺度不匹配")
        delta_rad = policy.config.delta_rad
    elif delta_rad is None:
        delta_rad = DEFAULT_DELTA_RAD
    model = Perception().to(device)
    if vision_from is not None:
        model.vision.load_state_dict(load_file(vision_from), strict=True)
    target = TargetEncoders(model)
    with PickCubeEnv(height=96, width=128, max_steps=max_steps, delta_rad=delta_rad) as env:
        data = [collect(env, seed + i, policy if i % 2 == 0 else None) for i in range(episodes + validation)]
    train, val = data[:episodes], data[episodes:]
    config = dict(seed=seed, episodes=episodes, validation=validation, max_steps=max_steps, device=device, delta_rad=delta_rad,
                  world_epochs=world_epochs, objective="next_latent", encoder_lr=1e-4, world_lr=1e-3,
                  vision_from=str(vision_from) if vision_from is not None else None, policy=str(policy_path) if policy else None,
                  train_steps=sum(len(ep.actions) for ep in train), validation_steps=sum(len(ep.actions) for ep in val))
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    optimizer = torch.optim.Adam([
        {"params": model.world.parameters(), "lr": config["world_lr"]},
        {"params": [*model.vision.parameters(), *model.joint.parameters(), *model.action.parameters()], "lr": config["encoder_lr"]},
    ])
    best = float("inf")
    with (out / "world.csv").open("x", newline="") as log:
        writer = csv.writer(log)
        writer.writerow(["epoch", "train_visual_mse", "train_joint_mse", "validation_visual_mse",
                         "validation_joint_mse", "repeat_visual_mse", "repeat_joint_mse", "spread_penalty",
                         "visual_std", "joint_std", "action_std", "score"])
        for epoch in range(1, world_epochs + 1):
            training = world_epoch(model, train, device, optimizer, target)
            test = world_epoch(model, val, device)
            if not np.isfinite(training + test).all():
                raise FloatingPointError("世界模型预测误差非有限")
            # 以本轮同一编码器的静止基线为参照，避免仅靠降低特征幅度取胜。
            score = sum(test[i] / max(test[i+2], 1e-6) for i in (0, 1)) + test[4]
            writer.writerow([epoch, *training[:2], *test, score])
            log.flush()
            if score < best:
                best = score
                metadata = {"epoch": str(epoch)}
                if delta_rad is not None:
                    metadata["delta_rad"] = str(delta_rad)
                save_file(model.state_dict(), out / "perception.tmp", metadata=metadata)
                (out / "perception.tmp").replace(out / "perception.safetensors")
    model.load_state_dict(load_file(out / "perception.safetensors"))
    for name in ("vision", "joint", "action"):
        save_file(getattr(model, name).state_dict(), out / f"{name}.safetensors")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=4_000_000)
    parser.add_argument("--episodes", type=int, default=128)
    parser.add_argument("--validation", type=int, default=16)
    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument("--delta-rad", type=float, help=f"每关节每步最大目标增量（弧度），默认 {DEFAULT_DELTA_RAD}，有策略时沿用策略配置")
    parser.add_argument("--world-epochs", type=int, default=30)
    parser.add_argument("--policy-path", type=Path, help="可选单步策略，隔局使用，其他局随机探索")
    parser.add_argument("--vision-from", type=Path, help="从 vision.safetensors 初始化视觉编码器并继续联合训练")
    pretrain(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
