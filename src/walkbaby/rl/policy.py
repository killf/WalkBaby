"""Actor and critic.

Both take the wrist image and a state vector; only the critic's state carries
the cube pose. The observation normalizer and the ``/255`` image scaling live
inside the modules, so the exported actor is the whole deployment contract.
"""

from __future__ import annotations

import torch
from torch import nn

from walkbaby.rl.normalizer import ObservationNormalizer
from walkbaby.rl.vision import SpatialSoftmaxCNN

HIDDEN_DIMS: tuple[int, ...] = (256, 256, 128)
CNN_CHANNELS: tuple[int, ...] = (16, 32)
CNN_KERNELS: tuple[int, ...] = (5, 3)
CNN_STRIDES: tuple[int, ...] = (2, 2)
INIT_STD = 1.0


def _mlp(in_dim: int, hidden_dims: tuple[int, ...], out_dim: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    dim = in_dim
    for hidden in hidden_dims:
        layers += [nn.Linear(dim, hidden), nn.ELU()]
        dim = hidden
    layers.append(nn.Linear(dim, out_dim))
    return nn.Sequential(*layers)


class _Trunk(nn.Module):
    """Shared shape: normalize the state, encode the image, concatenate."""

    def __init__(self, state_dim: int, image_shape: tuple[int, int, int]):
        super().__init__()
        self.normalizer = ObservationNormalizer(state_dim)
        self.cnn = SpatialSoftmaxCNN(image_shape, CNN_CHANNELS, CNN_KERNELS, CNN_STRIDES)
        self.out_dim = state_dim + self.cnn.out_dim

    def forward(self, state: torch.Tensor, image: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.normalizer(state), self.cnn(image)], dim=-1)


class Actor(nn.Module):
    """Deterministic mean action plus a learned scalar standard deviation."""

    def __init__(
        self,
        state_dim: int,
        image_shape: tuple[int, int, int],
        action_dim: int,
        hidden_dims: tuple[int, ...] = HIDDEN_DIMS,
    ):
        super().__init__()
        self.trunk = _Trunk(state_dim, image_shape)
        self.mlp = _mlp(self.trunk.out_dim, hidden_dims, action_dim)
        self.log_std = nn.Parameter(torch.log(torch.tensor(INIT_STD)))

    def forward(self, state: torch.Tensor, image: torch.Tensor) -> torch.Tensor:
        """The mean action; this is the graph the deployment side runs."""
        return self.mlp(self.trunk(state, image))

    def distribution(self, state: torch.Tensor, image: torch.Tensor) -> torch.distributions.Normal:
        mean = self.forward(state, image)
        return torch.distributions.Normal(mean, self.log_std.exp().expand_as(mean))


class Critic(nn.Module):
    """State value of a (state, image) pair."""

    def __init__(
        self,
        state_dim: int,
        image_shape: tuple[int, int, int],
        hidden_dims: tuple[int, ...] = HIDDEN_DIMS,
    ):
        super().__init__()
        self.trunk = _Trunk(state_dim, image_shape)
        self.mlp = _mlp(self.trunk.out_dim, hidden_dims, 1)

    def forward(self, state: torch.Tensor, image: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.trunk(state, image)).squeeze(-1)
