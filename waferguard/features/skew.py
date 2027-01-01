"""Cross-correlation clock-skew estimation between MES PM events and tool sensors (Sec 5.6)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from waferguard.core.logging import get_logger

logger = get_logger(__name__)


def estimate_chamber_clock_skew(
    chamber_tel: pd.DataFrame,
    chamber_pm: pd.DataFrame,
    sensor_col: str = "CHMBR_PRESS_mTorr",
    max_lag_s: int = 120,
    grid_step_s: int = 5,
) -> float:
    """Estimate tool clock offset ``offset*`` in seconds via cross-correlation (Section 5.6).

    Formula:
        ``offset* = argmax_tau sum_t m_PM(t) * s(t + tau), tau in [-120s, +120s]``

    A positive ``offset*`` means the tool clock runs ahead of MES (``ts_local = ts_MES + offset``),
    so subtracting ``offset*`` aligns tool telemetry back to MES time before ``merge_asof``.

    Args:
        chamber_tel: Telemetry DataFrame for one chamber containing ``ts`` and ``sensor_col``.
        chamber_pm: PM maintenance log DataFrame for the same chamber containing ``end_ts``.
        sensor_col: Sensor column exhibiting a post-PM step (default ``CHMBR_PRESS_mTorr``).
        max_lag_s: Maximum search lag in seconds (PRD: 120 s).
        grid_step_s: Discretization step in seconds for cross-correlation (default 5 s).

    Returns:
        Estimated clock offset in seconds (float in ``[-max_lag_s, +max_lag_s]``).
    """
    if chamber_tel.empty or chamber_pm.empty or sensor_col not in chamber_tel.columns:
        return 0.0

    tel_sorted = chamber_tel[["ts", sensor_col]].dropna().sort_values("ts")
    if len(tel_sorted) < 5:
        return 0.0

    ts_sec = tel_sorted["ts"].astype("int64").to_numpy(dtype=np.float64) / 1e9
    vals = tel_sorted[sensor_col].to_numpy(dtype=np.float64)
    med = float(np.median(vals))
    # Positive pressure elevation signal relative to chamber median baseline
    sig = np.maximum(vals - med, 0.0)

    pm_sec = chamber_pm["end_ts"].astype("int64").to_numpy(dtype=np.float64) / 1e9
    lags = np.arange(-max_lag_s, max_lag_s + 1, grid_step_s, dtype=np.float64)

    # Evaluate cross-correlation: align tool timestamps back by tau and check post-PM step
    # Tool recorded event at ts_local = pm_sec + offset_true -> step at pm_sec + tau
    best_lag = 0.0
    best_score = -np.inf
    step_window_s = max(60.0, float(np.median(np.diff(ts_sec))) * 2.0)

    for tau in lags:
        score = 0.0
        for p_t in pm_sec:
            target = p_t + tau
            # Compare post-event [target, target+win] vs pre-event [target-win, target]
            post_mask = (ts_sec >= target) & (ts_sec <= target + step_window_s)
            pre_mask = (ts_sec >= target - step_window_s) & (ts_sec < target)
            post_mean = float(sig[post_mask].mean()) if np.any(post_mask) else 0.0
            pre_mean = float(sig[pre_mask].mean()) if np.any(pre_mask) else 0.0
            score += post_mean - pre_mean
        if score > best_score:
            best_score = score
            best_lag = float(tau)

    return round(best_lag, 2)


def estimate_all_clock_skews(
    telemetry_df: pd.DataFrame,
    pm_df: pd.DataFrame,
    max_lag_s: int = 120,
    grid_step_s: int = 5,
) -> dict[str, float]:
    """Estimate clock skew offset (seconds) for every chamber present in telemetry."""
    chambers = telemetry_df["chamber_id"].astype(str).unique().tolist()
    offsets: dict[str, float] = {}
    for ch in sorted(chambers):
        c_tel = telemetry_df.loc[telemetry_df["chamber_id"].astype(str) == ch]
        c_pm = pm_df.loc[pm_df["chamber_id"].astype(str) == ch]
        offsets[ch] = estimate_chamber_clock_skew(
            c_tel, c_pm, max_lag_s=max_lag_s, grid_step_s=grid_step_s
        )
    logger.info("Estimated clock skew offsets for %d chambers", len(offsets))
    return offsets
