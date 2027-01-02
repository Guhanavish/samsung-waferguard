"""Conv2D sizing helpers, ResidualBlock, and SpatialAttention (PRD Section 5.2)."""

from __future__ import annotations

import torch
import torch.nn as nn


def conv_out(w: int, k: int, s: int, p: int) -> int:
    """Compute Conv2D output spatial dimension: ``floor((W + 2P - K) / S) + 1`` (Sec 5.2)."""
    return (w + 2 * p - k) // s + 1


def conv_transpose_out(w: int, k: int, s: int, p: int) -> int:
    """Compute ConvTranspose2d output dimension: ``(W - 1) * S - 2P + K`` (Sec 5.2)."""
    return (w - 1) * s - 2 * p + k


class ResidualBlock(nn.Module):
    """Two-layer residual block supporting stride-2 spatial downsampling."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 2) -> None:
        """Initialize residual conv path and optional projection shortcut."""
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        if stride != 1 or in_channels != out_channels:
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run residual forward pass."""
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + self.shortcut(x))


class SpatialAttention(nn.Module):
    """CBAM-style spatial attention module (K=7, S=1, P=3) preserving spatial dims."""

    def __init__(self, kernel_size: int = 7) -> None:
        """Initialize channel-pooled spatial attention conv layer."""
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(
            2, 1, kernel_size=kernel_size, stride=1, padding=padding, bias=False
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply learned spatial attention mask ``[B, 1, H, W]`` to feature maps."""
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        pooled = torch.cat([avg_out, max_out], dim=1)
        return x * self.sigmoid(self.conv(pooled))
