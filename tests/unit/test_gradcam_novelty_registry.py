"""Unit tests for one-batch overfit, Grad-CAM quadrant/rotation, NoveltyDetector, ModelRegistry."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from waferguard.models.dataset import SensorStandardizer, augment_wafer_tensor
from waferguard.models.gradcam import WaferGradCAM
from waferguard.models.losses import WaferJointLoss
from waferguard.models.network import WaferNetHybrid
from waferguard.models.novelty import NoveltyDetector, benjamini_hochberg_fdr
from waferguard.models.registry import ModelRegistry


class TestGradCAMNoveltyAndRegistry(unittest.TestCase):
    """Verify PRD Section 6.7 model tests: overfit, Grad-CAM localisation & rotation, novelty."""

    def test_one_batch_overfit_and_gradcam_quadrant_and_rotation_equivariance(self) -> None:
        torch.manual_seed(2026)
        imgs = torch.zeros(4, 3, 64, 64, dtype=torch.float32)
        yy, xx = torch.meshgrid(torch.arange(64), torch.arange(64), indexing="ij")
        rad = torch.sqrt((xx - 31.5) ** 2 + (31.5 - yy) ** 2) / 31.5
        inside = rad <= 1.0
        for b in range(4):
            imgs[b, 0] = inside.float()
            imgs[b, 2] = torch.where(inside, rad, torch.zeros_like(rad))

        quads = [
            (slice(12, 26), slice(12, 26)),
            (slice(12, 26), slice(38, 52)),
            (slice(38, 52), slice(38, 52)),
            (slice(38, 52), slice(12, 26)),
        ]
        for b, (rs, cs) in enumerate(quads):
            imgs[b, 0, rs, cs] = 0.0
            imgs[b, 1, rs, cs] = 1.0

        sens = torch.zeros(4, 48, dtype=torch.float32)
        y_cls = torch.tensor([0, 1, 2, 3], dtype=torch.long)
        y_sev = torch.tensor([10.0, 10.0, 10.0, 10.0], dtype=torch.float32)

        model = WaferNetHybrid(in_channels=3, num_classes=7, sensor_dim=48, dropout=0.0)
        loss_fn = WaferJointLoss(gamma=2.0, lambda_recon=0.2, lambda_severity=0.05)
        opt = torch.optim.Adam(model.parameters(), lr=3e-3)

        init_loss = 0.0
        final_loss = 0.0
        for step in range(35):
            opt.zero_grad()
            out = model(imgs, sens)
            loss, _ = loss_fn(out.logits, out.recon, out.severity, imgs, y_cls, y_sev)
            if step == 0:
                init_loss = float(loss.item())
            loss.backward()
            opt.step()
            final_loss = float(loss.item())

        self.assertLess(final_loss, init_loss * 0.25)

        gcam = WaferGradCAM(model)
        res_tl = gcam.generate(imgs[0], sens[0], target_class=0)
        self.assertLess(res_tl.peak_rc[0], 36)
        self.assertLess(res_tl.peak_rc[1], 36)

        rot_img = torch.rot90(imgs[0], k=1, dims=(1, 2))
        res_rot = gcam.generate(rot_img, sens[0], target_class=3)
        self.assertGreaterEqual(res_rot.peak_rc[0], 28)

        aug = augment_wafer_tensor(imgs[0], np.random.default_rng(7))
        self.assertEqual(tuple(aug.shape), (3, 64, 64))
        self.assertTrue(torch.isfinite(aug).all().item())

    def test_novelty_detector_fdr_and_model_registry_roundtrip(self) -> None:
        rng = np.random.default_rng(2026)
        val_mse = rng.normal(0.02, 0.005, size=200).clip(0.001)
        val_z = rng.normal(0.0, 1.0, size=(200, 16))
        det = NoveltyDetector(shrinkage=1e-3, fdr_q=0.05).fit(val_mse, val_z)

        known_mse = rng.normal(0.02, 0.005, size=80).clip(0.001)
        known_z = rng.normal(0.0, 1.0, size=(80, 16))
        zd_mse = rng.normal(0.18, 0.02, size=40).clip(0.05)
        zd_z = rng.normal(4.5, 1.0, size=(40, 16))

        ev = det.evaluate_zero_day(known_mse, known_z, zd_mse, zd_z)
        self.assertGreaterEqual(ev["auroc_combined"], 0.98)

        flags = benjamini_hochberg_fdr(np.array([0.001, 0.002, 0.5, 0.9]), q=0.05)
        self.assertTrue(bool(flags[0]) and bool(flags[1]) and not bool(flags[3]))

        model = WaferNetHybrid(in_channels=3, num_classes=7, sensor_dim=48)
        std_df = pd.DataFrame(
            {"wafer_id": ["W1", "W2"], "lot_id": ["L1", "L1"], "f0": [1.0, 2.0], "f1": [3.0, 5.0]}
        )
        std = SensorStandardizer().fit(std_df)
        with tempfile.TemporaryDirectory() as td:
            reg = ModelRegistry(Path(td) / "models")
            reg.save_version("v1", model, std, det, metrics={"macro_f1": 0.91}, promote=True)
            bundle = reg.load(device="cpu")
            self.assertEqual(bundle.version, "v1")
            self.assertEqual(bundle.metrics["macro_f1"], 0.91)
            verdicts = bundle.novelty.score_batch(zd_mse[:4], zd_z[:4], use_fdr=True)
            self.assertEqual(len(verdicts), 4)
            self.assertTrue(all(v.is_novel for v in verdicts))


if __name__ == "__main__":
    unittest.main(verbosity=2)
