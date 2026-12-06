"""Running observation statistics.

The statistics are buffers of an ``nn.Module``, so a trained policy carries them
and the exported ONNX contains the normalization. That matters: an in-sim
playback applies the normalizer anyway and hides a missing one, while the real
driver would feed raw observations into a policy that expects normalized ones.
"""

from __future__ import annotations

import torch
from torch import nn


class ObservationNormalizer(nn.Module):
    """Per-dimension running mean and variance, applied inside the model."""

    def __init__(self, dim: int, eps: float = 1e-8, clip: float = 10.0):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(1e-4))
        self.eps = eps
        self.clip = clip

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        normalized = (observation - self.mean) * torch.rsqrt(self.var + self.eps)
        return torch.clamp(normalized, -self.clip, self.clip)

    @torch.no_grad()
    def update(self, observation: torch.Tensor) -> None:
        """Fold one batch into the statistics (Welford's parallel form)."""
        observation = observation.to(self.mean.device)
        batch_count = observation.shape[0]
        batch_mean = observation.mean(dim=0)
        batch_var = observation.var(dim=0, unbiased=False)
        delta = batch_mean - self.mean
        total = self.count + batch_count
        self.mean += delta * batch_count / total
        m2 = (
            self.var * self.count
            + batch_var * batch_count
            + delta.square() * self.count * batch_count / total
        )
        self.var.copy_(m2 / total)
        self.count.copy_(total)
