"""Unit tests for memmap streaming, lot-disjoint splits, fab context, and Week 1 pipeline."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from waferguard.config import ROOT_DIR
from waferguard.data.wafer_maps import iter_wafer_batches
from waferguard.features.cohort import query_chamber_cohort_sync
from waferguard.features.pipeline import run_week1_pipeline
from waferguard.data.loaders import read_table


class TestWaferMapsContextAndPipeline(unittest.TestCase):
    """Verify full Week 1 pipeline, memmap streaming, cohort stats, and zero banned loops."""

    def test_end_to_end_week1_synthetic_pipeline_and_memmap_batches(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            proc = tmp / "processed"
            reps = tmp / "reports"
            evals = tmp / "eval_sets"

            summary = run_week1_pipeline(
                processed_dir=proc,
                reports_dir=reps,
                eval_sets_dir=evals,
                seed=2026,
                synthetic_lots=36,
                wafers_per_lot=8,
                sample_interval_s=30,
                max_workers=1,
            )
            self.assertEqual(summary["n_wafers"], 36 * 8)
            self.assertEqual(summary["n_investigations"], 60)
            self.assertEqual(summary["sensor_summary_dim"], 48)
            self.assertGreaterEqual(summary["memory_reduction_pct"], 50.0)
            self.assertTrue((reps / "week1.md").exists())
            self.assertTrue((evals / "investigations.jsonl").exists())
            self.assertEqual(len(summary["figures"]), 3)

            # Verify memmap batch generator yields exact shape and float32 normalized channel 2
            idx_df = read_table(proc / "wafer_maps_index.parquet")
            total_seen = 0
            for batch, labels, wids in iter_wafer_batches(
                proc / "wafer_maps.npy", idx_df, batch_size=64
            ):
                self.assertEqual(batch.dtype, np.float32)
                self.assertEqual(batch.shape[1:], (3, 64, 64))
                self.assertLessEqual(float(batch[:, 2].max()), 1.0 + 1e-6)
                self.assertEqual(len(labels), len(wids))
                total_seen += len(wids)
            self.assertEqual(total_seen, len(idx_df))

            # Verify cohort query runs cleanly on generated tables
            lots_df = read_table(proc / "wafer_lots.parquet")
            rte_df = read_table(proc / "tool_routing_steps.parquet")
            tel_part = read_table(
                proc / "chamber_telemetry/chamber_id=ETCH-07B/part-0.parquet"
            )
            tel_part["chamber_id"] = "ETCH-07B"
            c_stats = query_chamber_cohort_sync(
                chamber_id="ETCH-07B",
                center_ts=lots_df["start_ts"].iloc[5].to_pydatetime(),
                window_h=4.0,
                signature="Edge-Ring",
                sensors=["RF_FWD_PWR_W", "RF_HOURS"],
                lots_df=lots_df,
                routing_df=rte_df,
                aligned_tel_df=tel_part,
            )
            self.assertEqual(c_stats.chamber_id, "ETCH-07B")

    def test_zero_banned_pandas_loops_in_waferguard_package(self) -> None:
        pkg = ROOT_DIR / "waferguard"
        for py_file in pkg.rglob("*.py"):
            txt = py_file.read_text(encoding="utf-8")
            self.assertNotIn(".iterrows(", txt, f"Banned .iterrows in {py_file}")
            self.assertNotIn(".itertuples(", txt, f"Banned .itertuples in {py_file}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
