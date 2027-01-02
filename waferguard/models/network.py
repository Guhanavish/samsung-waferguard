"""WaferNetHybrid: Residual CNN + SpatialAttention + 3 Heads (PRD Sections 3.1 & 5.2)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from waferguard.models.blocks import ResidualBlock, SpatialAttention


@dataclass
class WaferNetOutput:
    """Structured forward output returned by ``WaferNetHybrid``."""

    logits: torch.Tensor
    recon: torch.Tensor
    severity: torch.Tensor
    z: torch.Tensor
    feat_map: torch.Tensor


class WaferNetHybrid(nn.Module):
    """Multi-task wafer-map architecture with classifier, masked autoencoder, and fusion head."""

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 7,
        sensor_dim: int = 48,
        use_attention: bool = True,
        use_sensor_fusion: bool = True,
        dropout: float = 0.2,
    ) -> None:
        """Initialize encoder, optional SpatialAttention, and all three output heads."""
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.sensor_dim = sensor_dim
        self.use_attention = use_attention
        self.use_sensor_fusion = use_sensor_fusion
        self.dropout_p = dropout

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.res1 = ResidualBlock(32, 64, stride=2)
        self.res2 = ResidualBlock(64, 128, stride=2)
        self.spatial_attn: nn.Module = (
            SpatialAttention(kernel_size=7) if use_attention else nn.Identity()
        )
        self.res3 = ResidualBlock(128, 256, stride=2)
        self.gap = nn.AdaptiveAvgPool2d((1, 1))

        self.head_cls = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout * 0.5),
            nn.Linear(128, num_classes),
        )
        self.head_decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 2, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid(),
        )
        self.head_severity = nn.Sequential(
            nn.Linear(256 + sensor_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout * 0.5),
            nn.Linear(128, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 1),
        )

    @property
    def last_res_block(self) -> nn.Module:
        """Return the final residual block (``res3``) targeted by Grad-CAM."""
        return self.res3

    def forward_stages(self, x_img: torch.Tensor) -> dict[str, tuple[int, ...]]:
        """Inspect intermediate tensor shapes for Section 5.2 shape-table verification."""
        s0 = self.stem(x_img)
        s1 = self.res1(s0)
        s2 = self.res2(s1)
        sa = self.spatial_attn(s2)
        s3 = self.res3(sa)
        dec = self.head_decoder(s3)
        return {
            "stem": tuple(s0.shape),
            "res1": tuple(s1.shape),
            "res2": tuple(s2.shape),
            "spatial_attn": tuple(sa.shape),
            "res3": tuple(s3.shape),
            "decoder": tuple(dec.shape),
        }

    def forward(
        self,
        x_img: torch.Tensor,
        x_sensor: torch.Tensor | None = None,
    ) -> WaferNetOutput:
        """Run joint forward pass returning logits, reconstruction, severity, and latent ``z``."""
        h = self.stem(x_img)
        h = self.res1(h)
        h = self.res2(h)
        h = self.spatial_attn(h)
        feat_map = self.res3(h)

        z = self.gap(feat_map).flatten(1)
        logits = self.head_cls(z)
        recon = self.head_decoder(feat_map)

        if x_sensor is None or not self.use_sensor_fusion:
            sensors = torch.zeros(
                (z.shape[0], self.sensor_dim), device=z.device, dtype=z.dtype
            )
        else:
            sensors = x_sensor

        severity = self.head_severity(torch.cat([z, sensors], dim=1)).squeeze(-1)
        return WaferNetOutput(
            logits=logits, recon=recon, severity=severity, z=z, feat_map=feat_map
        )

    def get_config(self) -> dict[str, object]:
        """Return serializable architecture hyperparameters for ``ModelRegistry``."""
        return {
            "in_channels": self.in_channels,
            "num_classes": self.num_classes,
            "sensor_dim": self.sensor_dim,
            "use_attention": self.use_attention,
            "use_sensor_fusion": self.use_sensor_fusion,
            "dropout": self.dropout_p,
        }
