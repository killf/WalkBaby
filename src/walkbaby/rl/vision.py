"""The vision encoder: a small conv stack read out by a spatial softmax.

A spatial softmax turns each feature map into the expected position of its
activation, which keeps the encoder's output a handful of coordinates instead of
a flattened feature map. That is what makes a tiny CNN enough for the pooled
wrist image, and it keeps the exported policy small.
"""

from __future__ import annotations

import torch
from torch import nn

INPUT_POOL = 2
"""Average-pool factor applied to the image before the convolutions.

MIOpen's dense-convolution backward pass is pathologically slow on gfx1151 (a
forward pass takes 1.18 ms, forward plus backward 37.29 ms), and the cost scales
with the pixel count. Halving the input resolution cuts the encoder's
forward+backward time by about 2.5x while a 30 mm cube still spans ~9 px, which
is plenty for telling the target's colour apart from the distractors'.
"""


class SpatialSoftmax(nn.Module):
    """Expected ``(x, y)`` of each channel's activation, in ``[-1, 1]``."""

    def __init__(self, channels: int, height: int, width: int, temperature: float = 1.0):
        super().__init__()
        self.temperature = nn.Parameter(torch.full((1, channels, 1, 1), temperature))
        ys = torch.linspace(-1.0, 1.0, height).view(1, 1, height, 1)
        xs = torch.linspace(-1.0, 1.0, width).view(1, 1, 1, width)
        self.register_buffer("grid_x", xs.expand(1, 1, height, width).clone())
        self.register_buffer("grid_y", ys.expand(1, 1, height, width).clone())
        self.out_dim = 2 * channels

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = features.shape
        # The grid buffers fix the input size; a different one fails to broadcast
        # here rather than silently producing wrong coordinates.
        scaled = features / self.temperature.clamp(min=1e-4)
        weights = torch.softmax(scaled.flatten(2), dim=-1).view(batch, channels, height, width)
        expected_x = (weights * self.grid_x).sum(dim=(2, 3))
        expected_y = (weights * self.grid_y).sum(dim=(2, 3))
        return torch.cat([expected_x, expected_y], dim=-1)


class SpatialSoftmaxCNN(nn.Module):
    """Conv stack over a ``(3, height, width)`` image in ``[0, 255]``."""

    def __init__(
        self,
        image_shape: tuple[int, int, int],
        output_channels: tuple[int, ...] = (16, 32),
        kernel_size: tuple[int, ...] = (5, 3),
        stride: tuple[int, ...] = (2, 2),
        temperature: float = 1.0,
        pool: int = INPUT_POOL,
    ):
        super().__init__()
        height, width, channels = image_shape
        assert height % pool == 0 and width % pool == 0, (
            f"a {height}x{width} image is not divisible by the pool factor {pool}"
        )
        layers: list[nn.Module] = [nn.AvgPool2d(pool)] if pool > 1 else []
        in_channels = channels
        for out_channels, kernel, step in zip(output_channels, kernel_size, stride):
            layers += [
                nn.Conv2d(in_channels, out_channels, kernel, step, kernel // 2),
                nn.ELU(),
            ]
            in_channels = out_channels
        self.conv = nn.Sequential(*layers)

        with torch.no_grad():
            probe = torch.zeros(1, channels, height, width)
            out_height, out_width = self.conv(probe).shape[-2:]
        self.head = SpatialSoftmax(in_channels, out_height, out_width, temperature)
        self.out_dim = self.head.out_dim

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """``(batch, height, width, 3)`` in ``[0, 255]`` -> ``(batch, 2 * channels)``."""
        pixels = image.permute(0, 3, 1, 2) / 255.0
        return self.head(self.conv(pixels))
