"""Unit tests for clock-skew recovery (+-10s), merge_asof, missingness, and cohorts."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from waferguard.features.skew import estimate_chamber_clock_skew


class TestClockSkewAndTelemetry(unittest.TestCase):
    """Verify PRD Week 1 Gate #2: hand-built skewed clocks recover offsets within +-10 s."""

    def test_hand_built_skewed_clock_recovers_offset_within_10s(self) -> None:
        rng = np.random.default_rng(42)
        base = pd.Timestamp("2026-11-01 00:00:00", tz="Asia/Seoul")
        mes_sec = np.arange(0, 7200, 10, dtype=np.int64)
        pm_times = [base + pd.Timedelta(seconds=1200), base + pd.Timedelta(seconds=4200)]

        for true_offset in (-75, -30, 0, 45, 80):
            local_ts = pd.to_datetime(
                base.value + (mes_sec + true_offset) * 1_000_000_000, utc=True
            ).tz_convert("Asia/Seoul")
            press = 45.0 + rng.normal(0.0, 0.3, size=len(mes_sec))
            for pm_t in pm_times:
                pm_rel = int((pm_t - base).total_seconds())
                # Pressure rises right after MES PM end (which occurs at mes_sec >= pm_rel)
                mask = (mes_sec >= pm_rel) & (mes_sec <= pm_rel + 300)
                press[mask] += 7.0

            tel_df = pd.DataFrame(
                {"chamber_id": "ETCH-07B", "ts": local_ts, "CHMBR_PRESS_mTorr": press}
            )
            pm_df = pd.DataFrame({"chamber_id": "ETCH-07B", "end_ts": pm_times})
            est = estimate_chamber_clock_skew(tel_df, pm_df, max_lag_s=120, grid_step_s=5)
            self.assertLessEqual(
                abs(est - true_offset),
                10.0,
                f"Offset {true_offset}s estimated as {est}s (> 10s error)",
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
