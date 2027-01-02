"""Unit tests for Conv2D shape table, WaferNetHybrid stages, FocalLoss, and masked MSE."""

from __future__ import annotations

import unittest

import numpy as np
import torch
import torch.nn.functional as F

from waferguard.models.blocks import conv_out, conv_transpose_out
from waferguard.models.losses import (
    FocalLoss,
    compute_cost_weighted_recall,
    compute_inv_sqrt_alpha,
    masked_recon_mse,
)
from waferguard.models.network import WaferNetHybrid


class TestBlocksAndLosses(unittest.TestCase):
    """Verify exact Section 5.2 shape table, FocalLoss math, and masked MSE invariants."""

    def test_conv_sizing_table_and_wafernet_stage_shapes(self) -> None:
        self.assertEqual(conv_out(64, 3, 1, 1), 64)
        self.assertEqual(conv_out(64, 3, 2, 1), 32)
        self.assertEqual(conv_out(32, 3, 2, 1), 16)
        self.assertEqual(conv_out(16, 7, 1, 3), 16)
        self.assertEqual(conv_out(16, 3, 2, 1), 8)
        self.assertEqual(conv_transpose_out(8, 4, 2, 1), 16)
        self.assertEqual(conv_transpose_out(16, 4, 2, 1), 32)
        self.assertEqual(conv_transpose_out(32, 4, 2, 1), 64)

        model = WaferNetHybrid(in_channels=3, num_classes=7, sensor_dim=48)
        x = torch.randn(2, 3, 64, 64)
        s = torch.randn(2, 48)
        stages = model.forward_stages(x)
        self.assertEqual(stages["stem"], (2, 32, 64, 64))
        self.assertEqual(stages["res1"], (2, 64, 32, 32))
        self.assertEqual(stages["res2"], (2, 128, 16, 16))
        self.assertEqual(stages["spatial_attn"], (2, 128, 16, 16))
        self.assertEqual(stages["res3"], (2, 256, 8, 8))
        self.assertEqual(stages["decoder"], (2, 2, 64, 64))

        out = model(x, s)
        self.assertEqual(tuple(out.logits.shape), (2, 7))
        self.assertEqual(tuple(out.recon.shape), (2, 2, 64, 64))
        self.assertEqual(tuple(out.severity.shape), (2,))
        self.assertEqual(tuple(out.z.shape), (2, 256))

    def test_focal_loss_equals_ce_at_gamma_zero_and_is_finite_and_downweights_easy(self) -> None:
        torch.manual_seed(2026)
        logits = torch.randn(16, 7)
        targets = torch.randint(0, 7, (16,))
        alpha = compute_inv_sqrt_alpha([100, 50, 200, 300, 150, 40, 2000])

        fl0 = FocalLoss(alpha=alpha, gamma=0.0)(logits, targets)
        ce = F.cross_entropy(logits, targets, weight=alpha)
        self.assertAlmostEqual(float(fl0.item()), float(ce.item()), places=5)

        extreme = torch.tensor([[-40.0, 40.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
        loss_ext = FocalLoss(gamma=2.0)(extreme, torch.tensor([0]))
        self.assertTrue(torch.isfinite(loss_ext).item())

        easy_logits = torch.tensor([[4.0, -2.0, -2.0]], requires_grad=True)
        hard_logits = torch.tensor([[-2.0, 2.0, 1.0]], requires_grad=True)
        FocalLoss(gamma=2.0)(easy_logits, torch.tensor([0])).backward()
        FocalLoss(gamma=2.0)(hard_logits, torch.tensor([0])).backward()
        assert easy_logits.grad is not None and hard_logits.grad is not None
        self.assertLess(
            float(easy_logits.grad.norm().item()),
            float(hard_logits.grad.norm().item()),
        )

    def test_masked_recon_mse_ignores_outside_wafer_pixels_and_cwr_weights(self) -> None:
        target = torch.zeros(1, 2, 8, 8)
        target[0, 0, 2:6, 2:6] = 1.0
        mask = torch.zeros(1, 8, 8)
        mask[0, 2:6, 2:6] = 1.0

        recon_clean = target.clone()
        recon_noisy_corners = target.clone()
        recon_noisy_corners[0, :, 0:2, 0:2] = 999.0

        self.assertAlmostEqual(
            float(masked_recon_mse(recon_clean, target, mask).item()), 0.0, places=6
        )
        self.assertAlmostEqual(
            float(masked_recon_mse(recon_noisy_corners, target, mask).item()), 0.0, places=6
        )

        y = np.array([0, 1, 2, 3, 4, 5, 6], dtype=np.int64)
        self.assertEqual(compute_cost_weighted_recall(y, y), 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
