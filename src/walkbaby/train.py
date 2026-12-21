from __future__ import annotations

import argparse
import csv
from collections import Counter
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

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

from walkbaby.tasks import pick_cube

CLIP_MODEL = "openai/clip-vit-base-patch32"
BUFFER_CAPACITY = 10_000
BATCH_SIZE = 64
STAGE_STEPS = 100
EPISODES = 10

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
    """控制率：30 Hz，真实驱动跑的就是这个。"""


SUBTASKS: dict[str, dict] = {
    "reach": {
        "prompt": "move the gripper to the {colour} cube",
        "reward": ("reach",),
        "done": ("reach", 0.8),
    },
    "grasp": {
        "prompt": "close the gripper around the {colour} cube and lift it",
        "reward": ("reach", "grasp", "lift"),
        "done": ("lift", 0.5),
    },
    "carry": {
        "prompt": "carry the {colour} cube over to the trash can",
        "reward": ("reach", "grasp", "lift", "place"),
        "done": ("place", 0.5),
    },
    "release": {
        "prompt": "drop the {colour} cube into the trash can",
        "reward": ("reach", "grasp", "lift", "place", "success"),
        "done": ("success", 0.5),
    },
}

STAGES = tuple(SUBTASKS)


class TaskEncoder:
    """每个子任务的提示词，编码成 CLIP 文本向量。"""

    def __init__(self, colour: str = "red", device: str = "cpu") -> None:
        tokenizer = CLIPTokenizer.from_pretrained(CLIP_MODEL)
        model = CLIPTextModel.from_pretrained(CLIP_MODEL).to(device).eval()
        self.embeddings: dict[str, torch.Tensor] = {}
        with torch.no_grad():
            for name, spec in SUBTASKS.items():
                prompt = spec["prompt"].format(colour=colour)
                tokens = tokenizer([prompt], padding=True, return_tensors="pt").to(device)
                self.embeddings[name] = model(**tokens).pooler_output[0].float().cpu()


PROCESSOR = VanillaObservationProcessorStep()


def make_scene(**kwargs) -> gym.Env:
    """场景，靠它的 gym id 建出来。

    域随机化一直开着：位置、偏航、色相、尺寸、地面样式，每个场景都重抽。
    """
    config = WalkBabyEnvConfig()
    return gym.make(config.gym_id, disable_env_checker=config.disable_env_checker, **config.gym_kwargs, **kwargs)


def to_tensors(obs: dict[str, np.ndarray], task: torch.Tensor, device: str) -> dict[str, torch.Tensor]:
    """场景的一次观测，变成策略要的、大小为 1 的一个批次。

    处理器把场景的词汇换成 LeRobot 的，再把相机变成编码器要的浮点张量。
    """
    batch = PROCESSOR.observation({**obs, "environment_state": task.numpy()})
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


def act(policy: GaussianActorPolicy, state: dict[str, torch.Tensor]) -> np.ndarray:
    return policy.select_action(state)[0].cpu().numpy()


def with_privileged(state: dict[str, torch.Tensor], env: pick_cube.PickCubeEnv, device: str) -> dict[str, torch.Tensor]:
    """把立方体的位置接到状态字典上。

    这个 key 只有 critic 的编码器读，actor 的编码器不认识它，所以策略看不到立方体。
    """
    value = torch.as_tensor(env.critic_state, device=device).unsqueeze(0)
    return {**state, PRIVILEGED: value}


def stage_reached(spec: dict, rewards: dict[str, float]) -> bool:
    """这个阶段是不是做完了。

    ``done`` 是那个奖励项和它得越过的阈值。``info["rewards"]`` 里是加权后的值，所以
    阈值要换算回该项自己的单位。
    """
    term, threshold = spec["done"]
    return rewards[term] > threshold * pick_cube.REWARD_WEIGHTS[term]


def write_log(path: Path, step: int, stage: str, rewards: dict[str, float], ends: Counter, diagnostics: dict[str, float]) -> None:
    """把这一段的平均奖励项和回合结束原因写进 CSV。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {"step": step, "stage": stage} | {f"reward/{k}": v for k, v in rewards.items()}
    row |= {f"terminated/{k}": v for k, v in ends.items()}
    row |= {f"diagnostic/{k}": v for k, v in diagnostics.items()}
    with path.open("a", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(row))
        if file.tell() == 0:
            writer.writeheader()
        writer.writerow(row)


def train(steps: int, device: str, encoder: TaskEncoder, out: Path, seed: int) -> GaussianActorPolicy:
    """训一个策略，让它按子任务的顺序走完一整个回合。

    ``seed`` 固定这次运行的场景抽取、初始权重和采样。少了它，两次运行连初始权重都不一样，
    就分不清是代码变了还是运气变了——够取距离的运行间波动实测有 40 mm。

    策略和 ``progress.csv`` 都落在 ``out`` 里。
    """
    torch.manual_seed(seed)
    env = make_scene(seed=seed, render=True)
    stage = 0
    task = encoder.embeddings[STAGES[0]]

    obs, _ = env.reset()
    state = with_privileged(to_tensors(obs, task, device), env.unwrapped, device)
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
        spec = SUBTASKS[STAGES[stage]]
        action = act(policy, state)
        next_obs, _, terminated, truncated, info = env.step(action)
        rewards = info["rewards"]
        if stage_reached(spec, rewards):
            # 这个阶段做完了：换下一条指令，下一个状态就带着它。
            stage = min(stage + 1, len(STAGES) - 1)
            task = encoder.embeddings[STAGES[stage]]
        next_state = with_privileged(to_tensors(next_obs, task, device), env.unwrapped, device)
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
        obs, state = next_obs, next_state
        for name, value in rewards.items():
            window[name] += value
        for name, value in info["diagnostics"].items():
            diagnostics[name] += value
        if buffer.size >= BATCH_SIZE:
            algorithm.update(iter([buffer.sample(BATCH_SIZE)]))
        if terminated or truncated:
            # 训练时每到一个回合边界就重抽一个场景，阶段从头开始。
            ends.update(name for name, hit in info["causes"].items() if hit)
            stage = 0
            task = encoder.embeddings[STAGES[0]]
            env.unwrapped.randomize_scene()
            obs, _ = env.reset()
            state = with_privileged(to_tensors(obs, task, device), env.unwrapped, device)
        if step % 100 == 0:
            write_log(
                out / "progress.csv",
                step,
                STAGES[stage],
                {name: value / (step + 1 - logged) for name, value in window.items()},
                ends,
                {name: value / (step + 1 - logged) for name, value in diagnostics.items()},
            )
            window = defaultdict(float)
            diagnostics = defaultdict(float)
            ends = Counter({name: 0 for name in pick_cube.CAUSES})
            logged = step + 1

    out.parent.mkdir(parents=True, exist_ok=True)
    policy.save_pretrained(out)
    return policy


def run(out: Path, device: str, encoder: TaskEncoder, episodes: int) -> Counter:
    """回放训练好的策略，数一下每个阶段各完成了多少次。

    四个阶段共用一个回合——机械臂一直抓着它刚抓到的立方体——所以只有回合本身结束时环境才复位。
    """
    policy = GaussianActorPolicy.from_pretrained(out).to(device).eval()
    counts: Counter = Counter()

    for episode in range(episodes):
        # 每个回合换一个种子：不然十次评估跑的是同一场景，等于只评估了一次。
        env = make_scene(seed=episode, render=True, play=True)
        obs, _ = env.reset()
        task = encoder.embeddings[STAGES[0]]
        state = to_tensors(obs, task, device)
        for index, name in enumerate(STAGES):
            spec = SUBTASKS[name]
            for _ in range(STAGE_STEPS):
                action = act(policy, state)
                obs, _, terminated, truncated, info = env.step(action)
                state = to_tensors(obs, task, device)
                if stage_reached(spec, info["rewards"]):
                    counts[name] += 1
                    break
                if terminated or truncated:
                    break
            if terminated or truncated:
                # 回合结束了：环境自己不复位，由这里（调用方）调 reset() 把状态恢复回去。
                obs, _ = env.reset()
                break
            task = encoder.embeddings[STAGES[min(index + 1, len(STAGES) - 1)]]
            state = to_tensors(obs, task, device)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["train", "play"])
    parser.add_argument("--steps", type=int, default=100_000)
    parser.add_argument("--out", type=Path, default=Path("logs/rl"))
    parser.add_argument("--seed", type=int, default=0, help="固定场景、初始权重和采样")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    encoder = TaskEncoder(device=args.device)

    if args.mode == "play":
        counts = run(out=args.out, device=args.device, encoder=encoder, episodes=EPISODES)
        for name in STAGES:
            print(f"{name}: {counts[name]}/{EPISODES}")
        return

    train(steps=args.steps, device=args.device, encoder=encoder, out=args.out, seed=args.seed)


if __name__ == "__main__":
    main()
