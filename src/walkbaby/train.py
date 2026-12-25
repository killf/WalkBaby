from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import TextIO

import numpy as np
import torch
from lerobot.configs import FeatureType
from lerobot.configs import PolicyFeature
from lerobot.policies import GaussianActorConfig
from lerobot.policies.gaussian_actor.modeling_gaussian_actor import GaussianActorObservationEncoder
from lerobot.policies.gaussian_actor.modeling_gaussian_actor import GaussianActorPolicy
from lerobot.rl.algorithms.sac import SACAlgorithm
from lerobot.rl.algorithms.sac import SACAlgorithmConfig
from lerobot.rl.buffer import ReplayBuffer
from safetensors.torch import load_model

from walkbaby.scene.pick_cube import CUBE_COLORS
from walkbaby.tasks.pick_cube import PickCubeEnv

BUFFER_CAPACITY = 10_000
BATCH_SIZE = 64
STEP_DISCOUNT = 0.999
HORIZON = 5  # 25 Hz 控制，每秒推理 5 次。

PRIVILEGED_CRITIC = True

STATE = "observation.state"
IMAGE = "observation.images.wrist_cam"
TASK = "observation.environment_state"
PRIVILEGED = "observation.privileged"


def to_tensors(obs: dict[str, np.ndarray], image: np.ndarray, target_color: str, device: str) -> dict[str, torch.Tensor]:
    """策略只读关节、腕部 RGB 图像和目标 RGB 颜色。"""
    joints = np.concatenate((obs["qpos"], obs["qvel"]))
    rgb = CUBE_COLORS[target_color.removesuffix("_cube")][:3]
    pixels = torch.as_tensor(image, device=device).permute(2, 0, 1).float() / 255
    return {
        STATE: torch.as_tensor(joints, dtype=torch.float32, device=device).unsqueeze(0),
        IMAGE: pixels.unsqueeze(0),
        TASK: torch.as_tensor(rgb, dtype=torch.float32, device=device).unsqueeze(0),
    }


class PrivilegedCriticEncoder(torch.nn.Module):
    """critic 的编码器：actor 的那份，再加一路特权观测。

    actor 的编码器不认识 ``observation.privileged`` 这个 key，所以策略看不到立方体——
    相机仍然是找到立方体的唯一渠道。底下的编码器和 actor 共用同一份权重：视觉特征得由
    critic 的 TD 损失来训（强信号），actor 用它的时候梯度是断开的（LeRobot 的
    ``shared_encoder`` 语义）。实测拆开两份编码器、只让 actor 的策略梯度训视觉编码器，
    够取距离在 4000 步后从 104 mm 退到 176 mm——所以这里共享。
    """

    def __init__(self, encoder: GaussianActorObservationEncoder, privileged_dim: int, latent_dim: int) -> None:
        super().__init__()
        self.encoder = encoder
        self.privileged_encoder = torch.nn.Sequential(
            torch.nn.Linear(privileged_dim, latent_dim),
            torch.nn.LayerNorm(latent_dim),
            torch.nn.Tanh(),
        )
        self._output_dim = encoder.output_dim + latent_dim

    @property
    def output_dim(self) -> int:
        return self._output_dim

    def forward(self, obs: dict[str, torch.Tensor], cache: dict[str, torch.Tensor] | None = None, detach: bool = False) -> torch.Tensor:
        base = self.encoder(obs, cache, detach)
        return torch.cat([base, self.privileged_encoder(obs[PRIVILEGED])], dim=-1)


def build_policy(shape: dict[str, tuple[int, ...]], action_dim: int, device: str) -> GaussianActorPolicy:
    config = GaussianActorConfig(
        input_features={
            STATE: PolicyFeature(type=FeatureType.STATE, shape=shape[STATE]),
            IMAGE: PolicyFeature(type=FeatureType.VISUAL, shape=shape[IMAGE]),
            TASK: PolicyFeature(type=FeatureType.ENV, shape=shape[TASK]),
        },
        output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(action_dim,))},
        # actor 和 critic 共用编码器：视觉特征由 critic 的 TD 损失来训。
        # critic 的编码器另外多接一路特权观测（见 PrivilegedCriticEncoder）。
        shared_encoder=True,
        freeze_vision_encoder=False,
        device=device,
    )
    return GaussianActorPolicy(config)


def with_privileged(state: dict[str, torch.Tensor], critic_state: np.ndarray, device: str) -> dict[str, torch.Tensor]:
    """把立方体的位置接到状态字典上。

    这个 key 只有 critic 的编码器读，actor 的编码器不认识它，所以策略看不到立方体。
    """
    value = torch.as_tensor(critic_state, device=device).unsqueeze(0)
    return {**state, PRIVILEGED: value}


def train(steps: int, device: str, out: Path, seed: int, pretrained: Path | None = None) -> GaussianActorPolicy:
    """训练单一策略完成整个拾取任务。"""
    if steps <= 0:
        raise ValueError("steps 必须大于 0")
    torch.manual_seed(seed)
    np.random.seed(seed)
    out.mkdir(parents=True, exist_ok=True)
    with PickCubeEnv(height=96, width=128) as env, (out / "progress.csv").open("w", newline="") as log:
        policy = _train(env, steps, device, seed, log, pretrained)
    policy.save_pretrained(out)
    return policy


def _train(env: PickCubeEnv, steps: int, device: str, seed: int, log: TextIO, pretrained: Path | None = None) -> GaussianActorPolicy:
    def observe(obs):
        state = to_tensors(obs, env.render(), env.target_color, device)
        if not PRIVILEGED_CRITIC:
            return state
        # 仅训练 critic 时使用真实物体位置。
        positions = np.concatenate([env.d.body(name).xpos for name in (env.target_color, "trash")])
        return with_privileged(state, positions.astype(np.float32), device)

    obs, _ = env.reset(seed=seed)
    state = observe(obs)
    shape = {key: tuple(value.shape[1:]) for key, value in state.items()}
    action_dim = env.action_space.shape[0]
    policy = build_policy(shape, HORIZON * action_dim, device)
    if pretrained is not None:
        load_model(policy, str(pretrained / "model.safetensors"))
    if PRIVILEGED_CRITIC:
        # critic 的编码器接上特权观测。必须在 SACAlgorithm 之前换：它建 critic 的头时按编码器
        # 的输出维度定输入维度。
        policy.encoder_critic = PrivilegedCriticEncoder(
            policy.encoder_actor, privileged_dim=shape[PRIVILEGED][0], latent_dim=policy.config.latent_dim,
        )
    policy.to(device).train()
    config = SACAlgorithmConfig.from_policy_config(policy.config)
    config.discount = STEP_DISCOUNT ** HORIZON
    # SAC 对整段动作的对数概率求和，按轨迹长度缩放初始熵权重。
    config.temperature_init /= HORIZON
    algorithm = SACAlgorithm(policy=policy, config=config)
    algorithm.make_optimizers_and_scheduler()
    buffer = ReplayBuffer(capacity=min(steps, BUFFER_CAPACITY), device=device, state_keys=list(shape))

    writer = csv.writer(log)
    writer.writerow(["step", "episode_id", "episode_step", "target", "reward", "total_reward", "terminated", "truncated", "end_reason"])
    episode_id = 1
    step = 0
    while step < steps:
        trajectory = policy.select_action(state)
        actions = trajectory[0].reshape(HORIZON, action_dim).cpu().numpy()
        chunk_reward = 0.0
        for i, action in enumerate(actions):
            obs, reward, terminated, truncated, _ = env.step(action)
            step += 1
            chunk_reward += STEP_DISCOUNT ** i * reward
            if step % 100 == 0 or step == steps or terminated or truncated:
                writer.writerow([
                    step, episode_id, env.current_step, env.target_color, reward, env.task_reward.total_reward,
                    terminated, truncated, env.task_reward.end_reason,
                ])
                log.flush()
            if terminated or truncated or step == steps:
                break

        # 训练步数耗尽时，跳过未执行完整且未结束回合的轨迹。
        if not (terminated or truncated) and i + 1 < HORIZON:
            break
        next_state = observe(obs)
        buffer.add(
            state=state,
            action=trajectory,
            reward=chunk_reward,
            next_state=next_state,
            done=terminated or truncated,
            truncated=truncated,
        )
        if buffer.size >= BATCH_SIZE:
            algorithm.update(iter([buffer.sample(BATCH_SIZE)]))
        state = next_state
        if (terminated or truncated) and step < steps:
            obs, _ = env.reset()
            episode_id += 1
            state = observe(obs)

    if PRIVILEGED_CRITIC:
        policy.encoder_critic = policy.encoder_actor
    return policy


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=1_000_000)
    parser.add_argument("--out", type=Path, default=Path("logs"))
    parser.add_argument("--seed", type=int, default=0, help="固定场景、初始权重和采样")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--pretrained", type=Path, help="用行为克隆模型初始化策略")
    args = parser.parse_args()
    train(**vars(args))


if __name__ == "__main__":
    main()
