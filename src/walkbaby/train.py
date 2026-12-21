"""在 LeRobot 自带的 RL 栈上训练。

策略、算法和回放缓冲区全部来自 ``lerobot.rl``，这个模块只负责在场景和缓冲区之间搬数据。
场景靠它的 gym id 建出来：``gym_walkbaby/pick_cube``。

任务被拆成四个子任务，它们是同一个回合里的四个阶段：

    reach    把夹爪移到立方体上        由 ``reach`` 付账
    grasp    合上夹爪并把它抬起来        由 ``lift`` 付账
    carry    把立方体搬到垃圾桶边        由 ``place`` 付账
    release  把立方体放进垃圾桶          由 ``success`` 付账

**一个**策略走完这四个阶段。子任务的指令用一个轻量 CLIP 文本塔编码，作为
``observation.environment_state`` 进入策略，于是同一个策略能把"把夹爪移到红色立方体"
和"把红色立方体搬到垃圾桶"读成两条不同的指令。每到一个阶段，指令和付账的奖励项一起换。

四个阶段必须共用一个回合：``lift`` 和 ``place`` 都被"夹爪咬着立方体"门控着，而抓取
发生在同一个回合的上一阶段，所以那些门在第 3、4 阶段自然满足。分成四个各自训练的
策略是学不到后三个阶段的——单独训练时策略根本抓不到立方体，也就没有任何学习信号。

    python -m walkbaby.train train --out logs/rl
    python -m walkbaby.train play  --out logs/rl --episodes 10
"""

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
"""轻量的 CLIP：提示词不会变，只要文本塔就够。"""

BUFFER_CAPACITY = 10_000
"""回放缓冲区容量。一条转移要存两张 128x96 的 float32 图像，约 290 KB，
一万条约 2.9 GB 内存，所以它不能跟着 --steps 一起长。"""

STATE = "observation.state"
IMAGE = "observation.images.wrist_cam"
TASK = "observation.environment_state"
PRIVILEGED = "observation.privileged"
"""特权观测在状态字典里的 key：立方体在哪。

actor 的编码器只读它认识的那几个 key，这个不在里面，所以策略看不到立方体；critic 的
编码器多读一路它。导出 ONNX 时这个 key 不能进图——真机没有立方体的位置。
"""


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
"""子任务，编排就按这个顺序走。

``reward`` 是这个阶段付账的那些场景奖励项：到这一阶段为止已经用到的全部项。
``done`` 是说这个阶段做完了的那个奖励项，以及它得越过的阈值。

阈值是每个阶段自己的，因为那几个项的单位不一样：``reach`` 是距离和钳口夹角上的高斯核，
0.8 要求夹持点已经贴到立方体上、钳口也基本摆正；``lift`` 和 ``place`` 还要叠上"正抓着"
这个前提，所以 0.5 才是"抬起来了""到垃圾桶上面了"。

两条规则：

**一个阶段只能靠它被付账的东西往下走**，所以 ``done`` 那一项必须在 ``reward`` 里——
否则它会停在一个更便宜、却不是这一阶段目标的位置上，比如只顾着靠近立方体却永远不去
合拢夹爪。

**前提项也要付。** ``lift`` 和 ``place`` 都被"抓着"门控着，而"抓着"是上一阶段教会
的；如果这一阶段不付 ``reach``，策略在抓取阶段就会离开立方体——实测正是如此：抓取阶段
的窗口里 ``reach`` 掉到 0.03，而 ``grasp`` 一直是 0，因为合拢夹爪根本碰不到立方体。
后面阶段的项不给，所以策略没法去刷一个更后面的、更便宜的奖励。
"""

assert all(
    term in pick_cube.REWARD_TERMS for spec in SUBTASKS.values() for term in spec["reward"]
), "有子任务在为一个任务里并不存在的奖励项付账"
"""两层就是靠奖励项的名字对上的。"""

assert all(spec["done"][0] in spec["reward"] for spec in SUBTASKS.values()), (
    "有子任务靠一个它不被付账的奖励项往下走"
)
"""阶段只能靠它被付账的东西往下走。"""

STAGES = tuple(SUBTASKS)
"""阶段的顺序，也就是 ``SUBTASKS`` 自己的顺序。"""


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
"""LeRobot 自带的观测处理器：场景的词汇进去，LeRobot 的词汇出来。"""


def make_scene(dr: bool = False, **kwargs) -> gym.Env:
    """场景，靠它的 gym id 建出来。

    ``dr`` 打开域随机化里那几项带区间的参数：立方体尺寸、垃圾桶尺寸与颜色、地面样式
    和机械臂颜色。不开它，场景仍然不是固定的——立方体的位置、偏航和色相以及垃圾桶的
    位置，每个场景都重抽。那是任务本身，不是域随机化。
    """
    config = WalkBabyEnvConfig()
    if dr:
        kwargs["config"] = pick_cube.PickCubeConfig(randomization=pick_cube.DOMAIN_RANDOMIZATION)
    return gym.make(
        config.gym_id,
        disable_env_checker=config.disable_env_checker,
        **config.gym_kwargs,
        **kwargs,
    )


def to_tensors(
    obs: dict[str, np.ndarray], task: torch.Tensor, device: str
) -> dict[str, torch.Tensor]:
    """场景的一次观测，变成策略要的、大小为 1 的一个批次。

    处理器把场景的词汇换成 LeRobot 的，再把相机变成编码器要的浮点张量。
    """
    batch = PROCESSOR.observation({**obs, "environment_state": task.numpy()})
    return {key: value.to(device) for key, value in batch.items()}


class PrivilegedCriticEncoder(torch.nn.Module):
    """critic 的编码器：actor 的那份，再加一路特权观测。

    LeRobot 的 critic 和 actor 共用同一份输入特征，所以立方体的位置要么谁都看不到，要么
    谁都看得到。这里让 critic 的编码器比 actor 的多读一路 ``observation.privileged``
    （立方体在哪），actor 的编码器不认识这个 key，所以策略看不到它——相机仍然是找到立方体
    的唯一渠道。

    底下的编码器和 actor 共用同一份权重：视觉特征得由 critic 的 TD 损失来训，那是个强
    信号，actor 用它的时候梯度是断开的（LeRobot 的 ``shared_encoder`` 语义）。实测把两份
    编码器拆开、只让 actor 的策略梯度去训视觉编码器，够取距离在 4000 步后从 104 mm 退到
    176 mm——所以这里共享。
    """

    def __init__(
        self, encoder: GaussianActorObservationEncoder, privileged_dim: int, latent_dim: int
    ) -> None:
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

    def forward(
        self,
        obs: dict[str, torch.Tensor],
        cache: dict[str, torch.Tensor] | None = None,
        detach: bool = False,
    ) -> torch.Tensor:
        base = self.encoder(obs, cache, detach)
        return torch.cat([base, self.privileged_encoder(obs[PRIVILEGED])], dim=-1)


def build_policy(
    shape: dict[str, tuple[int, ...]], action_dim: int, device: str
) -> GaussianActorPolicy:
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


def with_privileged(
    state: dict[str, torch.Tensor], env: pick_cube.PickCubeEnv, device: str
) -> dict[str, torch.Tensor]:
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


def write_log(
    path: Path,
    step: int,
    stage: str,
    rewards: dict[str, float],
    ends: Counter,
    diagnostics: dict[str, float],
) -> None:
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


def train(
    steps: int,
    device: str,
    encoder: TaskEncoder,
    batch_size: int = 64,
    out: Path | None = None,
    log: Path | None = None,
    dr: bool = False,
    seed: int = 0,
    privileged_critic: bool = True,
) -> GaussianActorPolicy:
    """训一个策略，让它按子任务的顺序走完一整个回合。

    ``seed`` 把整次运行钉死：场景的抽取顺序、策略的初始权重、SAC 的采样。少了它，两次
    运行连初始权重都不一样，就分不清是代码变了还是运气变了——够取距离的运行间波动实测
    有 40 mm。

    ``privileged_critic`` 决定 critic 看不看得到立方体的位置。它默认开着（这是任务设计
    里定的）。同一个 seed 下的对照（12 000 步，开着 79.3 mm，关着 82.4 mm）没有测出
    好处——两条曲线基本重合。要下结论就用同一个 ``--seed`` 多种子各跑一遍。
    """
    torch.manual_seed(seed)
    env = make_scene(seed=seed, render=True, dr=dr)
    stage = 0
    task = encoder.embeddings[STAGES[0]]

    obs, _ = env.reset()
    state = with_privileged(to_tensors(obs, task, device), env.unwrapped, device)
    shape = {key: tuple(value.shape[1:]) for key, value in state.items()}
    policy = build_policy(shape, env.action_space.shape[0], device)
    if privileged_critic:
        # critic 的编码器接上特权观测。必须在 SACAlgorithm 之前换：它建 critic 的头时按编码器
        # 的输出维度定输入维度。
        policy.encoder_critic = PrivilegedCriticEncoder(
            policy.encoder_actor,
            privileged_dim=env.unwrapped.critic_state_dim,
            latent_dim=policy.config.latent_dim,
        )
    policy.train()
    algorithm = SACAlgorithm(
        policy=policy, config=SACAlgorithmConfig.from_policy_config(policy.config)
    )
    algorithm.make_optimizers_and_scheduler()
    buffer = ReplayBuffer(
        capacity=min(steps, BUFFER_CAPACITY), device=device, state_keys=list(shape)
    )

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
        if buffer.size >= batch_size:
            algorithm.update(iter([buffer.sample(batch_size)]))
        if terminated or truncated:
            # 训练时每到一个回合边界就重抽一个场景，阶段从头开始。
            ends.update(name for name, hit in info["causes"].items() if hit)
            stage = 0
            task = encoder.embeddings[STAGES[0]]
            env.unwrapped.randomize_scene()
            obs, _ = env.reset()
            state = with_privileged(to_tensors(obs, task, device), env.unwrapped, device)
        if log and step % 100 == 0:
            write_log(
                log,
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

    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        policy.save_pretrained(out)
    return policy


def run(
    checkpoint: Path,
    device: str,
    encoder: TaskEncoder,
    episodes: int = 1,
    max_steps: int = 100,
    dr: bool = False,
) -> Counter:
    """回放训练好的策略，数一下每个阶段各完成了多少次。

    四个阶段共用一个回合——机械臂一直抓着它刚抓到的立方体——所以只有回合本身结束
    时环境才复位。
    """
    policy = GaussianActorPolicy.from_pretrained(checkpoint).to(device).eval()
    counts: Counter = Counter()

    for episode in range(episodes):
        # 每个回合换一个种子：不然十次评估跑的是同一场景，等于只评估了一次。
        env = make_scene(seed=episode, render=True, dr=dr, play=True)
        obs, _ = env.reset()
        task = encoder.embeddings[STAGES[0]]
        state = to_tensors(obs, task, device)
        for index, name in enumerate(STAGES):
            spec = SUBTASKS[name]
            for _ in range(max_steps):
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
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--colour", default="red")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", type=Path, default=Path("logs/rl"))
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0, help="把整次运行钉死")
    parser.add_argument(
        "--no-privileged-critic",
        dest="privileged_critic",
        action="store_false",
        help="critic 不看立方体的位置",
    )
    parser.add_argument("--dr", action="store_true", help="打开域随机化")
    args = parser.parse_args()
    encoder = TaskEncoder(colour=args.colour, device=args.device)

    if args.mode == "play":
        counts = run(
            args.out,
            args.device,
            encoder,
            episodes=args.episodes,
            dr=args.dr,
        )
        for name in STAGES:
            print(f"{name}: {counts[name]}/{args.episodes}")
        return

    train(
        steps=args.steps,
        device=args.device,
        encoder=encoder,
        batch_size=args.batch_size,
        out=args.out,
        log=args.out / "progress.csv",
        dr=args.dr,
        seed=args.seed,
        privileged_critic=args.privileged_critic,
    )


if __name__ == "__main__":
    main()
