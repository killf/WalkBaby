"""使用成功拾取轨迹预训练现有 SAC 策略。"""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from walkbaby.scene.pick_cube import CUBE_COLORS
from walkbaby.train import HORIZON
from walkbaby.train import IMAGE
from walkbaby.train import STATE
from walkbaby.train import TASK
from walkbaby.train import build_policy


def batches(files, device, rng):
    # 分组读取，避免将所有图像一次性放入内存。末尾不满五步的动作不参与训练。
    for start in range(0, len(files), 32):
        images, states, colors, actions = [], [], [], []
        for path in files[start:start + 32]:
            with np.load(path) as data:
                action, state = data["action"], data["state"]
                n = len(action) // HORIZON
                if len(state) != (len(action) + HORIZON - 1) // HORIZON:
                    raise ValueError(f"{path} 的观测间隔与策略不匹配")
                images.append(data["image"][:n])
                states.append(state[:n])
                color = CUBE_COLORS[str(data["target"]).removesuffix("_cube")][:3]
                colors.append(np.tile(color, (n, 1)))
                actions.append(action[:n * HORIZON].reshape(n, -1))
        x, q, c, y = map(np.concatenate, (images, states, colors, actions))
        order = rng.permutation(len(y))
        for i in range(0, len(y), 128):
            idx = order[i:i + 128]
            obs = {
                IMAGE: torch.as_tensor(x[idx], device=device).permute(0, 3, 1, 2).float() / 255,
                STATE: torch.as_tensor(q[idx], device=device),
                TASK: torch.as_tensor(c[idx], dtype=torch.float32, device=device),
            }
            yield obs, torch.as_tensor(y[idx], dtype=torch.float32, device=device)


def run_epoch(actor, files, device, rng, optimizer=None):
    actor.train(optimizer is not None)
    error, count = torch.zeros((), device=device), 0
    with torch.set_grad_enabled(optimizer is not None):
        for obs, target in batches(files, device, rng):
            # SAC 的 actor.forward 会断开共享视觉编码器的梯度，模仿学习时需要一并训练。
            features = actor.network(actor.encoder(obs))
            mean = actor.mean_layer(features)
            prediction = mean.tanh()
            if optimizer is not None:
                # 在 tanh 前拟合示范动作的分布，避免随机初始化的方差淹没学到的动作。
                raw = torch.atanh(target.clamp(-0.999, 0.999))
                std = actor.std_layer(features.detach()).exp()
                std_loss = torch.nn.functional.gaussian_nll_loss(mean.detach(), raw, std.square() + 0.02 ** 2)
                loss = torch.nn.functional.mse_loss(prediction, target) + 0.01 * std_loss
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            error += (prediction.detach() - target).abs().sum()
            count += target.numel()
    return error.item() / count


def pretrain(data, out, epochs, device, seed):
    files = sorted(data.glob("*.npz"))
    if len(files) < 2 or epochs < 1:
        raise ValueError("至少需要两条轨迹和一轮训练")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    rng.shuffle(files)
    split = max(1, len(files) // 20)
    valid, train = files[:split], files[split:]
    out.mkdir(parents=True, exist_ok=True)
    (out / "validation.txt").write_text("".join(f"{p.name}\n" for p in valid))
    policy = build_policy({IMAGE: (3, 96, 128), STATE: (12,), TASK: (3,)}, HORIZON * 6, device).to(device)
    optimizer = torch.optim.AdamW(policy.actor.parameters(), lr=0.0005)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=0.00005)
    with (out / "metrics.csv").open("w", newline="") as log:
        writer = csv.writer(log)
        writer.writerow(["epoch", "train_mae", "validation_mae"])
        for epoch in range(epochs + 1):
            train_mae = None
            if epoch:
                rng.shuffle(train)
                train_mae = run_epoch(policy.actor, train, device, rng, optimizer)
                scheduler.step()
            valid_mae = run_epoch(policy.actor, valid, device, rng)
            writer.writerow([epoch, train_mae, valid_mae])
            log.flush()
            print(f"{epoch}/{epochs} validation MAE {valid_mae:.5f}", flush=True)
    policy.save_pretrained(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/pretrain"))
    parser.add_argument("--out", type=Path, default=Path("logs/pretrained"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    pretrain(**vars(parser.parse_args()))
