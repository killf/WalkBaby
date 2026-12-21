from __future__ import annotations

import argparse
import csv
from collections import Counter
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

import gymnasium as gym
import numpy as np
import torch
from lerobot.configs import FeatureType
from lerobot.configs import PolicyFeature
from lerobot.envs.configs import EnvConfig
from lerobot.policies import GaussianActorConfig
from lerobot.policies.gaussian_actor.modeling_gaussian_actor import GaussianActorObservationEncoder
from lerobot.policies.gaussian_actor.modeling_gaussian_actor import GaussianActorPolicy
from lerobot.processor.observation_processor import VanillaObservationProcessorStep
from lerobot.rl.algorithms.sac import SACAlgorithm
from lerobot.rl.algorithms.sac import SACAlgorithmConfig
from lerobot.rl.buffer import ReplayBuffer
from transformers import CLIPTextModel
from transformers import CLIPTokenizer

from walkbaby.scene import COLORS
from walkbaby.tasks import pick_cube

CLIP_MODEL = "openai/clip-vit-base-patch32"
BUFFER_CAPACITY = 10_000
BATCH_SIZE = 64

PRIVILEGED_CRITIC = True

STATE = "observation.state"
IMAGE = "observation.images.wrist_cam"
TASK = "observation.environment_state"
PRIVILEGED = "observation.privileged"


@EnvConfig.register_subclass("walkbaby")
@dataclass
class WalkBabyEnvConfig(EnvConfig):
    """拾取立方体的环境，在 LeRobot 的工具看来是这样。"""

    task: str | None = pick_cube.TASK_NAME
    fps: int = 30


SUBTASKS: dict[str, dict] = {
    "reach": {
        "prompt": "find the {color} cube with the wrist camera and point the gripper at it",
        "reward": ("search", "reach"),
        "done": ("reach", 0.8),
    },
    "grasp": {
        "prompt": "approach the {color} cube, grasp it and lift it",
        "reward": ("approach", "grasp", "lift"),
        "done": ("lift", 0.5),
    },
    "carry": {
        "prompt": "carry the {color} cube over to the trash can",
        "reward": ("grasp", "lift", "place"),
        "done": ("place", 0.5),
    },
    "release": {
        "prompt": "drop the {color} cube into the trash can",
        "reward": ("success",),
        "done": ("success", 0.5),
    },
}


@torch.no_grad()
def encode_tasks(device: str) -> dict[str, np.ndarray]:
    """训练前一次性编码每个阶段的所有颜色指令。"""
    tokenizer = CLIPTokenizer.from_pretrained(CLIP_MODEL)
    model = CLIPTextModel.from_pretrained(CLIP_MODEL).to(device).eval()
    prompts = {f"{name}_{color}": spec["prompt"].format(color=color) for name, spec in SUBTASKS.items() for color in COLORS}
    tokens = tokenizer(list(prompts.values()), padding=True, return_tensors="pt").to(device)
    vectors = model(**tokens).pooler_output.float().cpu().numpy()
    return dict(zip(prompts, vectors, strict=True))


PROCESSOR = VanillaObservationProcessorStep()


def make_scene(**kwargs) -> gym.Env:
    """场景，靠它的 gym id 建出来。

    域随机化一直开着：位置、偏航、目标颜色、尺寸、地面样式，每个场景都重抽。
    """
    config = WalkBabyEnvConfig()
    return gym.make(config.gym_id, disable_env_checker=config.disable_env_checker, **config.gym_kwargs, **kwargs)


def to_tensors(obs: dict[str, np.ndarray], task: np.ndarray, device: str) -> dict[str, torch.Tensor]:
    """场景的一次观测，变成策略要的、大小为 1 的一个批次。

    处理器把场景的词汇换成 LeRobot 的，再把相机变成编码器要的浮点张量。
    """
    batch = PROCESSOR.observation({**obs, "environment_state": task})
    return {key: value.to(device) for key, value in batch.items()}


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
        device=device,
    )
    return GaussianActorPolicy(config)


def with_privileged(state: dict[str, torch.Tensor], env: pick_cube.PickCubeEnv, device: str) -> dict[str, torch.Tensor]:
    """把立方体的位置接到状态字典上。

    这个 key 只有 critic 的编码器读，actor 的编码器不认识它，所以策略看不到立方体。
    """
    value = torch.as_tensor(env.critic_state, device=device).unsqueeze(0)
    return {**state, PRIVILEGED: value}


class Stage:
    """只有达标才切换指令。"""

    def __init__(self) -> None:
        self._remaining = iter(SUBTASKS)
        self.name = next(self._remaining)

    def reached(self, rewards: dict[str, float]) -> bool:
        term, threshold = SUBTASKS[self.name]["done"]
        return rewards[term] > threshold * pick_cube.REWARD_WEIGHTS[term]

    def advance(self) -> None:
        self.name = next(self._remaining, self.name)


class Curriculum:
    """按顺序训练，预算是最短练习时间，不是跳过未学会动作的理由。"""

    def __init__(self, steps: int, through: str, target_color: str | None):
        self.phase = Stage()
        self.through = through
        self.colors = {target_color} if target_color else set(COLORS)
        self.completed: set[str] = set()
        self.phase_steps = max(1, steps // (list(SUBTASKS).index(through) + 1))
        self.elapsed = 0

    def update(self, stage: Stage, color: str, rewards: dict[str, float], terminated: bool) -> None:
        self.elapsed += 1
        if terminated or not stage.reached(rewards):
            return
        if stage.name == self.phase.name:
            self.completed.add(color)
            if self.phase.name == self.through or self.elapsed < self.phase_steps or self.completed != self.colors:
                return
            self.phase.advance()
            self.completed.clear()
            self.elapsed = 0
        # 先前学过的子任务仍须在本回合做完；始终保留手里夹住的立方体。
        stage.advance()


def write_log(file: TextIO, step: int, stage: str, phase: str, rewards: dict[str, float], ends: Counter, diagnostics: dict[str, float]) -> None:
    """把这一段的平均奖励项和回合结束原因写进 CSV。"""
    row = {"step": step, "stage": stage, "training_stage": phase} | {f"reward/{k}": v for k, v in rewards.items()}
    row |= {f"terminated/{k}": v for k, v in ends.items()}
    row |= {f"diagnostic/{k}": v for k, v in diagnostics.items()}
    writer = csv.DictWriter(file, fieldnames=list(row))
    if file.tell() == 0:
        writer.writeheader()
    writer.writerow(row)
    file.flush()


def train(steps: int, device: str, out: Path, seed: int, *, target_color: str | None = None, through: str = "release") -> GaussianActorPolicy:
    """训一个策略，让它按子任务的顺序走完一整个回合。

    ``seed`` 固定这次运行的场景抽取、初始权重和采样。少了它，两次运行连初始权重都不一样，
    就分不清是代码变了还是运气变了——够取距离的运行间波动实测有 40 mm。

    策略和 ``progress.csv`` 都落在 ``out`` 里。
    """
    if steps <= 0:
        raise ValueError("steps 必须大于 0")
    embeddings = encode_tasks(device)
    torch.manual_seed(seed)
    out.mkdir(parents=True, exist_ok=True)
    config = pick_cube.PickCubeConfig(target_color=target_color)
    with make_scene(seed=seed, config=config, render=True) as env, (out / "progress.csv").open("w", newline="") as log:
        policy = _train(env, steps, device, embeddings, log, Curriculum(steps, through, target_color))
    policy.save_pretrained(out)
    np.savez(out / "instructions.npz", **embeddings)
    return policy


def _train(env: gym.Env, steps: int, device: str, embeddings: dict[str, np.ndarray], log: TextIO, curriculum: Curriculum) -> GaussianActorPolicy:
    def observe(obs):
        state = to_tensors(obs, embeddings[f"{stage.name}_{env.unwrapped.target_color}"], device)
        return with_privileged(state, env.unwrapped, device) if PRIVILEGED_CRITIC else state

    stage = Stage()
    obs, _ = env.reset()
    state = observe(obs)
    shape = {key: tuple(value.shape[1:]) for key, value in state.items()}
    policy = build_policy(shape, env.action_space.shape[0], device)
    if PRIVILEGED_CRITIC:
        # critic 的编码器接上特权观测。必须在 SACAlgorithm 之前换：它建 critic 的头时按编码器
        # 的输出维度定输入维度。
        policy.encoder_critic = PrivilegedCriticEncoder(
            policy.encoder_actor, privileged_dim=env.unwrapped.critic_state_dim, latent_dim=policy.config.latent_dim
        )
    policy.train()
    algorithm = SACAlgorithm(policy=policy, config=SACAlgorithmConfig.from_policy_config(policy.config))
    algorithm.make_optimizers_and_scheduler()
    buffer = ReplayBuffer(capacity=min(steps, BUFFER_CAPACITY), device=device, state_keys=list(shape))

    window: dict[str, float] = defaultdict(float)
    diagnostics: dict[str, float] = defaultdict(float)
    ends: Counter = Counter({name: 0 for name in pick_cube.CAUSES})
    logged = 0
    for step in range(steps):
        env.unwrapped.set_iteration(step, steps)
        window_stage = stage.name
        spec = SUBTASKS[stage.name]
        action = policy.select_action(state)[0].cpu().numpy()
        next_obs, _, terminated, truncated, info = env.step(action)
        rewards = info["rewards"]
        phase = curriculum.phase.name
        curriculum.update(stage, env.unwrapped.target_color, rewards, terminated)
        next_state = observe(next_obs)
        buffer.add(
            state=state,
            action=torch.as_tensor(action, device=device).unsqueeze(0),
            reward=pick_cube.subtask_reward(rewards, spec["reward"]),
            next_state=next_state,
            # 只有真正的终止才打断自举（done=True）：超时截断的下一状态仍然有价值，
            # critic 继续从它自举。
            done=terminated,
            truncated=truncated,
        )
        state = next_state
        for name, value in rewards.items():
            window[name] += value
        for name in SUBTASKS:
            diagnostics[f"active_{name}"] += float(window_stage == name)
        for name, value in info["diagnostics"].items():
            diagnostics[name] += value
        if buffer.size >= BATCH_SIZE:
            algorithm.update(iter([buffer.sample(BATCH_SIZE)]))
        if terminated or truncated:
            # 训练时每到一个回合边界就重抽一个场景，阶段从头开始。
            ends.update(name for name, hit in info["causes"].items() if hit)
            if step + 1 < steps:
                stage = Stage()
                env.unwrapped.randomize_scene()
                obs, _ = env.reset()
                state = observe(obs)
        if (step + 1) % 100 == 0 or step + 1 == steps or phase != curriculum.phase.name:
            write_log(
                log,
                step + 1,
                window_stage,
                phase,
                {name: value / (step + 1 - logged) for name, value in window.items()},
                ends,
                {name: value / (step + 1 - logged) for name, value in diagnostics.items()},
            )
            window = defaultdict(float)
            diagnostics = defaultdict(float)
            ends = Counter({name: 0 for name in pick_cube.CAUSES})
            logged = step + 1

    return policy


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=100_000)
    parser.add_argument("--out", type=Path, default=Path("logs/rl"))
    parser.add_argument("--seed", type=int, default=0, help="固定场景、初始权重和采样")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--target-color", choices=COLORS, help="指定目标颜色，默认每回合随机选择")
    parser.add_argument("--through", choices=SUBTASKS, default="release", help="训练到哪个子任务为止")
    args = parser.parse_args()
    train(**vars(args))


if __name__ == "__main__":
    main()
