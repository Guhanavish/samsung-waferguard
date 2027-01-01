"""Upstream chamber cohort query engine over aligned Parquet tables (Section 3.3 & A.1)."""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from waferguard.domain.descriptors import CohortStats


def query_chamber_cohort_sync(
    chamber_id: str,
    center_ts: datetime,
    window_h: float,
    signature: str,
    sensors: list[str],
    lots_df: pd.DataFrame,
    routing_df: pd.DataFrame,
    aligned_tel_df: pd.DataFrame,
    estimated_skews_s: dict[str, float] | None = None,
) -> CohortStats:
    """Compute cohort yield delta, signature lift, and sensor drift within ``+-window_h``.

    Args:
        chamber_id: Candidate upstream process chamber ID (e.g. ``ETCH-07B``).
        center_ts: Lot processing timestamp at ``chamber_id``.
        window_h: Half-window in hours (PRD: 4 h).
        signature: Observed defect pattern (e.g. ``Edge-Ring``).
        sensors: Sensor channels to evaluate drift z-scores on.
        lots_df: ``wafer_lots`` DataFrame.
        routing_df: ``tool_routing_steps`` DataFrame.
        aligned_tel_df: Skew-corrected chamber telemetry DataFrame.
        estimated_skews_s: Optional chamber skew map for audit transparency.

    Returns:
        ``CohortStats`` with numeric cohort evidence.
    """
    center = pd.Timestamp(center_ts)
    if center.tzinfo is None:
        center = center.tz_localize("Asia/Seoul")
    win = timedelta(hours=window_h)

    ch_routes = routing_df.loc[routing_df["chamber_id"].astype(str) == chamber_id].copy()
    ts_col = "mes_in_ts" if "mes_in_ts" in ch_routes.columns else "track_in_ts"
    in_win = ch_routes.loc[
        (ch_routes[ts_col] >= center - win) & (ch_routes[ts_col] <= center + win)
    ]
    cohort_lot_ids = set(in_win["lot_id"].astype(str))
    cohort_lots = lots_df.loc[lots_df["lot_id"].astype(str).isin(cohort_lot_ids)]

    n_lots = int(len(cohort_lots))
    n_wafers = int(cohort_lots["n_wafers"].sum()) if n_lots > 0 else 0

    baseline_match = float((lots_df["dominant_pattern"].astype(str) == signature).mean())
    cohort_match = (
        float((cohort_lots["dominant_pattern"].astype(str) == signature).mean())
        if n_lots > 0
        else 0.0
    )
    lift = round(cohort_match / max(baseline_match, 0.01), 2)

    baseline_yield = float(lots_df["lot_yield"].mean()) * 100.0
    cohort_yield = float(cohort_lots["lot_yield"].mean()) * 100.0 if n_lots > 0 else baseline_yield
    yield_delta = round(cohort_yield - baseline_yield, 2)

    # Sensor drift z-scores inside +-window_h relative to chamber baseline
    ch_tel = aligned_tel_df.loc[aligned_tel_df["chamber_id"].astype(str) == chamber_id]
    t_col = "ts_aligned" if "ts_aligned" in ch_tel.columns else "ts"
    tel_win = ch_tel.loc[(ch_tel[t_col] >= center - win) & (ch_tel[t_col] <= center + win)]

    sensor_drift: dict[str, dict[str, float]] = {}
    max_z = 0.0
    for s in sensors:
        if s not in ch_tel.columns or tel_win.empty:
            continue
        base_vals = ch_tel[s].dropna().to_numpy(dtype=np.float64)
        win_vals = tel_win[s].dropna().to_numpy(dtype=np.float64)
        if len(base_vals) < 5 or len(win_vals) == 0:
            continue
        b_mean = float(np.mean(base_vals))
        b_std = max(float(np.std(base_vals)), 1e-6)
        z_shift = float((np.mean(win_vals) - b_mean) / b_std)
        max_z = max(max_z, abs(z_shift))
        if s == "RF_HOURS":
            sensor_drift[s] = {"value": round(float(np.max(win_vals)), 1)}
        else:
            sensor_drift[s] = {"z_score": round(z_shift, 2)}

    hours_since_clean = (
        round(float(tel_win["hours_since_pm"].median()), 1)
        if "hours_since_pm" in tel_win.columns and tel_win["hours_since_pm"].notna().any()
        else 0.0
    )
    skew_s = float((estimated_skews_s or {}).get(chamber_id, 0.0))

    if lift >= 2.0 and max_z >= 2.0:
        strength = "STRONG"
    elif lift >= 1.5 or max_z >= 1.5:
        strength = "MODERATE"
    else:
        strength = "WEAK"

    return CohortStats(
        chamber_id=chamber_id,
        cohort_lots=n_lots,
        cohort_wafers=n_wafers,
        signature_match_rate=round(cohort_match, 3),
        baseline_match_rate=round(baseline_match, 3),
        lift=lift,
        yield_delta_pts=yield_delta,
        sensor_drift=sensor_drift,
        hours_since_wet_clean=hours_since_clean,
        skew_corrected_s=skew_s,
        evidence_strength=strength,
    )
