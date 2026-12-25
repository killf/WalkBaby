"""用 SAC 训练 ACT 的动作序列预测器。"""
from dataclasses import dataclass

import torch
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
from torch import nn
from torch.distributions import Independent
from torch.distributions import Normal
from torch.distributions import TanhTransform
from torch.distributions import TransformedDistribution


@PreTrainedConfig.register_subclass("walkbaby_act_sac")
@dataclass
class ACTSACConfig(GaussianActorConfig):
    chunk_size: int = 5


class ACTActor(nn.Module):
    """共享观测编码器由 Critic 更新，ACT 根据空间特征预测每一步的动作分布。"""

    def __init__(self, encoder: GaussianActorObservationEncoder, config: ACTSACConfig, action_dim: int):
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
        self.image_proj = nn.Conv2d(config.image_encoder_hidden_dim, dim, 1)
        self.image_pos = ACTSinusoidalPositionEmbedding2d(dim // 2)
        self.state_pos = nn.Embedding(2, dim)
        self.transformer = ACTEncoder(act)
        self.decoder = ACTDecoder(act)
        self.queries = nn.Embedding(config.chunk_size, dim)
        self.head = nn.Linear(dim, 2 * (action_dim // config.chunk_size))

    def predict(self, obs, cache=None):
        with torch.no_grad():
            if cache is None:
                cache = self.encoder.get_cached_image_features(obs)
            state = self.encoder.state_encoder(obs[OBS_STATE])
            color = self.encoder.env_encoder(obs[OBS_ENV_STATE])
        # 保留每个图像位置，让关节和颜色特征能够与画面中的不同区域交互。
        image = self.image_proj(cache[self.encoder.image_keys[0]].detach())
        pixels = image.flatten(2).permute(2, 0, 1)
        positions = self.image_pos(image).flatten(2).permute(2, 0, 1)
        tokens = torch.cat([torch.stack([state, color]), pixels])
        positions = torch.cat([self.state_pos.weight[:, None], positions])
        memory = self.transformer(tokens, pos_embed=positions)
        queries = self.queries.weight[:, None]
        inputs = queries.new_zeros(len(queries), state.shape[0], queries.shape[-1])
        decoded = self.decoder(inputs, memory, decoder_pos_embed=queries, encoder_pos_embed=positions)
        return self.head(decoded.transpose(0, 1)).chunk(2, dim=-1)

    def forward(self, obs, observation_features=None):
        mean, log_std = self.predict(obs, observation_features)
        mean = mean.flatten(1)
        std = log_std.flatten(1).clamp(-5, 1).exp()
        distribution = TransformedDistribution(Independent(Normal(mean, std), 1), [TanhTransform(cache_size=1)])
        actions = distribution.rsample()
        return actions, distribution.log_prob(actions), mean


class ACTSACPolicy(GaussianActorPolicy):
    config_class = ACTSACConfig
    name = "walkbaby_act_sac"

    def _init_actor(self, continuous_action_dim):
        self.actor = ACTActor(self.encoder_actor, self.config, continuous_action_dim)

    @torch.no_grad()
    def predict_action_chunk(self, batch):
        """评估时输出确定性动作，形状为 (batch, chunk_size, joints)。"""
        mean, _ = self.actor.predict(batch)
        return mean.tanh()
