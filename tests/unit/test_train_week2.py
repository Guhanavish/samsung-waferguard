"""End-to-end Week 2 smoke test verifying baseline, WaferNetHybrid, registry, and 6 figures."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from waferguard.features.pipeline import run_week1_pipeline
from waferguard.models.train import build_experiment_grid, run_week2_training


class TestWeek2TrainPipeline(unittest.TestCase):
    """Verify full Week 2 training pipeline and 12-run experiment grid definition."""

    def test_experiment_grid_has_12_wafernet_runs(self) -> None:
        grid = build_experiment_grid(epochs=10, batch_size=64, seed=2026)
        self.assertEqual(len(grid), 12)
        names = {cfg.run_name for cfg in grid}
        self.assertIn("wafernet_gamma0", names)
        self.assertIn("wafernet_gamma2_full", names)
        self.assertIn("wafernet_no_attention", names)
        self.assertIn("wafernet_no_aug", names)

    def test_end_to_end_week2_smoke_run_writes_artifacts_and_figures(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            proc = tmp / "processed"
            art = tmp / "artifacts"
            reps = tmp / "reports"
            evals = tmp / "eval_sets"

            run_week1_pipeline(
                processed_dir=proc,
                reports_dir=reps,
                eval_sets_dir=evals,
                seed=2026,
                synthetic_lots=24,
                wafers_per_lot=6,
                sample_interval_s=30,
                max_workers=1,
            )
            metrics = run_week2_training(
                processed_dir=proc,
                artifacts_dir=art,
                reports_dir=reps,
                epochs=1,
                batch_size=32,
                seed=2026,
                quick_smoke=True,
                device="cpu",
            )
            self.assertIn("macro_f1", metrics)
            self.assertIn("zero_day_auroc", metrics)
            self.assertTrue((art / "models" / "promoted.json").exists())
            self.assertTrue((art / "models" / "v1" / "model.pt").exists())
            self.assertTrue((art / "thresholds" / "thresholds.yaml").exists())
            self.assertTrue((reps / "week2.md").exists())
            self.assertTrue((reps / "week2_experiments.csv").exists())
            for fig_name in (
                "confusion_matrix.png",
                "per_class_pr_curves.png",
                "novelty_mse_histograms.png",
                "novelty_roc_curve.png",
                "gradcam_grid.png",
                "reconstruction_examples.png",
            ):
                self.assertTrue((reps / "figures" / fig_name).exists(), f"Missing {fig_name}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
