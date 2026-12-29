"""ACT 视觉策略，支持 SAC 和仅通过世界模型优化的 V11。"""
import copy
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from lerobot.configs import FeatureType
from lerobot.configs import PolicyFeature
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTDecoder
from lerobot.policies.act.modeling_act import ACTEncoder
from lerobot.policies.act.modeling_act import ACTSinusoidalPositionEmbedding2d
from lerobot.policies.gaussian_actor.configuration_gaussian_actor import GaussianActorConfig
from lerobot.policies.gaussian_actor.modeling_gaussian_actor import GaussianActorObservationEncoder
from lerobot.policies.gaussian_actor.modeling_gaussian_actor import GaussianActorPolicy
from lerobot.utils.constants import OBS_ENV_STATE
from lerobot.utils.constants import OBS_STATE
from safetensors.torch import load_file
from safetensors.torch import save_file
from torch import nn
from torch.distributions import Independent
from torch.distributions import Normal
from torch.distributions import TanhTransform
from torch.distributions import TransformedDistribution

from walkbaby.scene.pick_cube import CUBE_COLORS
from walkbaby.world import CHANNELS
from walkbaby.world import FEATURE_SIZE
from walkbaby.world import JOINT
from walkbaby.world import JOINT_SIZE
from walkbaby.world import MEMORY
from walkbaby.world import MEMORY_SIZE
from walkbaby.world import VISUAL
from walkbaby.world import Perception


@PreTrainedConfig.register_subclass("walkbaby_act_sac")
@dataclass
class ACTSACConfig(GaussianActorConfig):
    chunk_size: int = 1
    use_world_model: bool = False
    latent_inputs: bool = False
    shared_task_encoder: bool = False  # 仅为严格加载旧版共享存档保留。


@dataclass(frozen=True)
class FieldACTConfig:
    device: str
    latent_dim: int = 256
    chunk_size = 1
    use_world_model = True


def projection(size, dim):
    return nn.Sequential(nn.Linear(size, dim), nn.LayerNorm(dim), nn.Tanh())


class WorldTokens(nn.Module):
    """策略和双 Q 分别学习自己的任务、关节与记忆投影。"""

    def __init__(self, dim, joint_size, goal=None):
        super().__init__()
        self.joints = projection(joint_size, dim)
        self.goal = goal if goal is not None else projection(3, dim)
        self.memory = projection(MEMORY_SIZE, dim)

    def forward(self, obs):
        return self.joints(obs[JOINT]), self.goal(obs[TASK]), self.memory(obs[MEMORY])


class WorldCriticEncoder(WorldTokens):
    def __init__(self, dim, joint_size, goal=None):
        super().__init__(dim, joint_size, goal)
        self.image = projection(FEATURE_SIZE, dim)
        self.output_dim = 4 * dim

    def forward(self, obs, cache=None):
        return torch.cat((*super().forward(obs), self.image(obs[VISUAL].flatten(1))), dim=-1)


class ACTActor(nn.Module):
    """根据腕部图像、关节状态和目标颜色预测动作分布。"""

    def __init__(self, encoder: GaussianActorObservationEncoder | WorldTokens, config: ACTSACConfig | FieldACTConfig, action_dim: int):
        super().__init__()
        if config.chunk_size <= 0 or action_dim % config.chunk_size:
            raise ValueError("动作维度必须是轨迹长度的整数倍")
        self.encoder = encoder
        dim = config.latent_dim
        act = ACTConfig(
            chunk_size=config.chunk_size, n_action_steps=config.chunk_size, use_vae=False,
            dim_model=dim, n_heads=4, dim_feedforward=2 * dim, n_encoder_layers=2, n_decoder_layers=2,
            dropout=0.0, pretrained_backbone_weights=None, device=config.device,
        )
        if config.use_world_model:
            # 每个 2×2 邻域拼到通道维，再投影为一个 token。
            self.image_proj = nn.Sequential(nn.PixelUnshuffle(2), nn.Conv2d(4 * CHANNELS, dim, 1))
        else:
            self.image_proj = nn.Conv2d(config.image_encoder_hidden_dim, dim, 1)
        self.image_pos = ACTSinusoidalPositionEmbedding2d(dim // 2)
        self.state_pos = nn.Embedding(3 if config.use_world_model else 2, dim)
        self.transformer = ACTEncoder(act)
        self.decoder = ACTDecoder(act)
        self.queries = nn.Embedding(config.chunk_size, dim)
        self.head = nn.Linear(dim, 2 * (action_dim // config.chunk_size))

    def predict(self, obs, cache=None, *, detach_visual=True):
        if isinstance(self.encoder, WorldTokens):
            context = self.encoder(obs)
            features = obs[VISUAL]
        else:
            # V9 旧存档的共享编码器仅由 Critic 更新。
            with torch.no_grad():
                if cache is None:
                    cache = self.encoder.get_cached_image_features(obs)
                context = (self.encoder.state_encoder(obs[OBS_STATE]), self.encoder.env_encoder(obs[OBS_ENV_STATE]))
            features = cache[self.encoder.image_keys[0]]
        image = self.image_proj(features.detach() if detach_visual else features)
        pixels = image.flatten(2).permute(2, 0, 1)
        positions = self.image_pos(image).flatten(2).permute(2, 0, 1)
        tokens = torch.cat([torch.stack(context), pixels])
        positions = torch.cat([self.state_pos.weight[:, None], positions])
        memory = self.transformer(tokens, pos_embed=positions)
        queries = self.queries.weight[:, None]
        inputs = queries.new_zeros(len(queries), image.shape[0], queries.shape[-1])
        decoded = self.decoder(inputs, memory, decoder_pos_embed=queries, encoder_pos_embed=positions)
        return self.head(decoded.transpose(0, 1)).chunk(2, dim=-1)

    def distribution_params(self, obs, cache=None):
        mean, log_std = self.predict(obs, cache)
        return mean, log_std.clamp(-5, 1).exp()

    def forward(self, obs, observation_features=None):
        mean, std = self.distribution_params(obs, observation_features)
        mean = mean.flatten(1)
        distribution = TransformedDistribution(Independent(Normal(mean, std.flatten(1)), 1), [TanhTransform(cache_size=1)])
        actions = distribution.rsample()
        return actions, distribution.log_prob(actions), mean


def _world_observation(perception, obs, previous, action):
    memory = None if previous is None else previous[MEMORY]
    visual, joint, current = perception.step(obs[IMAGE], obs[STATE], memory, action)
    return {JOINT: joint, TASK: obs[TASK], VISUAL: visual, MEMORY: current}


class ACTSACPolicy(GaussianActorPolicy):
    config_class = ACTSACConfig
    name = "walkbaby_act_sac"

    def _init_encoders(self):
        if not self.config.use_world_model:
            return super()._init_encoders()
        if self.config.chunk_size != 1 or self.config.shared_encoder or not self.config.freeze_vision_encoder:
            raise ValueError("世界模型模式要求单步动作、独立投影和冻结视觉")
        self.shared_encoder = False
        self.perception = Perception(latent_inputs=self.config.latent_inputs).requires_grad_(False).eval()
        joint_size = JOINT_SIZE if self.config.latent_inputs else 12
        self.encoder_actor = WorldTokens(self.config.latent_dim, joint_size)
        goal = self.encoder_actor.goal if self.config.shared_task_encoder else None
        self.encoder_critic = WorldCriticEncoder(self.config.latent_dim, joint_size, goal)

    def train(self, mode=True):
        super().train(mode)
        if self.config.use_world_model:
            self.perception.eval()
        return self

    def prepare_observation(self, obs, previous=None, action=None):
        """只在采样时调用。每局首帧不传历史，后续传入上一帧的记忆和动作。"""
        if not self.config.use_world_model:
            return obs
        return _world_observation(self.perception, obs, previous, action)

    def _init_actor(self, continuous_action_dim):
        self.actor = ACTActor(self.encoder_actor, self.config, continuous_action_dim)

    @torch.no_grad()
    def predict_action_chunk(self, batch):
        """评估时输出确定性动作，形状为 (batch, chunk_size, joints)。"""
        mean, _ = self.actor.predict(batch)
        return mean.tanh()


class FieldACTPolicy(nn.Module):
    """V11 只持有 ACT 和感知模块。真实交互和预测轨迹使用相同的动作分布。"""

    name = "walkbaby_act_field_v11"

    def __init__(self, device: str, latent_dim: int = 256):
        super().__init__()
        self.config = FieldACTConfig(device, latent_dim)
        self.perception = Perception().requires_grad_(False).eval()
        self.actor = ACTActor(WorldTokens(latent_dim, JOINT_SIZE), self.config, 6)
        self.to(device)

    def prepare_observation(self, obs, previous=None, action=None):
        return _world_observation(self.perception, obs, previous, action)

    def sample_action(self, state):
        mean, scale = self.actor.predict(state, detach_visual=False)
        # 平滑限制采样标准差，保留最低探索噪声，不依赖熵温度优化器。
        std = 0.1 + 0.9 * scale.sigmoid()
        return (mean + std * torch.randn_like(mean)).tanh()[:, 0], mean[:, 0]

    @torch.no_grad()
    def select_action(self, state):
        return self.sample_action(state)[0]

    @torch.no_grad()
    def predict_action_chunk(self, batch):
        return self.actor.predict(batch)[0].tanh()

    def save_pretrained(self, path: Path):
        path.mkdir(parents=True, exist_ok=True)
        save_file(self.state_dict(), path / "model.tmp")
        (path / "model.tmp").replace(path / "model.safetensors")
        config = dict(type=self.name, latent_dim=self.config.latent_dim, chunk_size=1)
        (path / "config.json").write_text(json.dumps(config, indent=2) + "\n")


def load_policy(path: Path, device: str) -> ACTSACPolicy | FieldACTPolicy:
    """按独立的存档类型严格加载 ACT 策略，可在同一批场景中比较。"""
    config = json.loads((path / "config.json").read_text())
    kind = config["type"]
    if kind == FieldACTPolicy.name:
        if config["chunk_size"] != 1:
            raise ValueError("V11 只支持单步 ACT 策略")
        policy = FieldACTPolicy(device, config["latent_dim"])
        policy.load_state_dict(load_file(path / "model.safetensors"), strict=True)
        return policy.eval()
    if kind != ACTSACPolicy.name:
        raise ValueError(f"无法识别的 ACT 存档类型 {kind}")
    policy = ACTSACPolicy.from_pretrained(path, strict=True, local_files_only=True, cli_overrides=[f"--device={device}"])
    if policy.config.shared_task_encoder:
        # 旧存档只存了一份任务权重。加载后值保持相同，后续参数和优化器互不影响。
        policy.encoder_critic.goal = copy.deepcopy(policy.encoder_actor.goal)
        policy.config.shared_task_encoder = False
    return policy


STATE = "observation.state"
IMAGE = "observation.images.wrist_cam"
TASK = "observation.environment_state"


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


def build_policy(shape: dict[str, tuple[int, ...]], action_dim: int, device: str, *, chunk_size: int = 1,
                 world_model: Path | None = None, joint_world: bool = False) -> ACTSACPolicy:
    uses_world = world_model is not None or joint_world
    if uses_world and (shape[IMAGE] != (3, 96, 128) or shape[STATE] != (12,) or action_dim != 6):
        raise ValueError("世界模型要求 96×128 RGB 图像、12 维关节状态和 6 维动作")
    weights = load_file(world_model) if world_model is not None else None
    config = ACTSACConfig(
        chunk_size=chunk_size,
        input_features={
            STATE: PolicyFeature(type=FeatureType.STATE, shape=shape[STATE]),
            IMAGE: PolicyFeature(type=FeatureType.VISUAL, shape=shape[IMAGE]),
            TASK: PolicyFeature(type=FeatureType.ENV, shape=shape[TASK]),
        },
        output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(action_dim,))},
        shared_encoder=not uses_world,
        freeze_vision_encoder=uses_world,
        use_world_model=uses_world,
        latent_inputs=joint_world if weights is None else any(k.startswith("joint.") for k in weights),
        device=device,
    )
    policy = ACTSACPolicy(config)
    if weights is not None:
        policy.perception.load_state_dict(weights, strict=True)
    return policy
