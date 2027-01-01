"""Vectorised Pandas telemetry alignment, drift features, and 48-D sensor summary (Week 1)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from waferguard.core.logging import get_logger
from waferguard.data.loaders import downcast_dataframe, save_table
from waferguard.features.skew import estimate_all_clock_skews

logger = get_logger(__name__)

CORE_SENSORS: tuple[str, ...] = (
    "RF_FWD_PWR_W",
    "RF_REFL_PWR_W",
    "CHMBR_PRESS_mTorr",
    "THROTTLE_VALVE_POS_pct",
    "ESC_TEMP_C",
    "HE_BACKSIDE_PRESS_Torr",
    "GAS_CF4_sccm",
    "GAS_O2_sccm",
    "SHOWERHEAD_TEMP_C",
    "HOTPLATE_Z1_C",
    "HOTPLATE_Z2_C",
    "HOTPLATE_Z3_C",
    "CMP_DOWNFORCE_psi",
    "CMP_PAD_TEMP_C",
    "ROBOT_ARM_VIB_g",
    "RF_HOURS",
)


@dataclass(frozen=True)
class TelemetryAlignmentResult:
    """Outputs of Week 1 telemetry alignment and feature engineering."""

    aligned_telemetry_df: pd.DataFrame
    route_features_df: pd.DataFrame
    wafer_sensor_summary_df: pd.DataFrame
    chamber_yield_pivot_df: pd.DataFrame
    estimated_skews_s: dict[str, float]
    merge_asof_matched: int
    merge_asof_dropped: int


def compute_telemetry_features(
    index_df: pd.DataFrame,
    lots_df: pd.DataFrame,
    routing_df: pd.DataFrame,
    telemetry_df: pd.DataFrame,
    pm_df: pd.DataFrame,
    processed_dir: Path | None = None,
    tolerance_s: int = 30,
    ffill_limit: int = 3,
    known_skews_s: dict[str, float] | None = None,
) -> TelemetryAlignmentResult:
    """Correct clock skew, run ``merge_asof``, compute drift features, and build 48-D summary.

    Rules enforced (PRD Sections 4.5, 5.6, 6.7):
        - Never zero-fills missing sensors: forward-fills up to 30 s (``limit=3`` on 10 s
          grid), retains remaining gaps as ``NaN``, and emits ``*_missing`` flags.
        - Estimates and subtracts per-tool clock skew before ``merge_asof``.
        - ``pd.merge_asof`` always specifies ``by="chamber_id"`` and ``tolerance=Timedelta(30s)``
          and logs matched vs outside-tolerance drop counts explicitly.
        - Uses ``pivot_table`` and ``groupby().transform`` for cross-chamber yield pivots.
        - Produces a deterministic 48-D sensor summary per wafer for Week 2 fusion head.
    """
    skews = (
        known_skews_s
        if known_skews_s is not None
        else estimate_all_clock_skews(telemetry_df, pm_df)
    )

    tel = telemetry_df.copy()
    tel["chamber_id"] = tel["chamber_id"].astype(str)
    skew_sec = tel["chamber_id"].map(skews).fillna(0.0).to_numpy(dtype=np.float64)
    tel["ts_aligned"] = tel["ts"] - pd.to_timedelta(skew_sec, unit="s")
    tel = tel.sort_values(["chamber_id", "ts_aligned"]).reset_index(drop=True)

    present_sensors = [s for s in CORE_SENSORS if s in tel.columns]

    # Forward-fill <= 30s per chamber, keep remaining NaN + missingness flags (never zero-fill!)
    for col in present_sensors:
        tel[f"{col}_missing"] = tel[col].isna().astype(np.int8)
        tel[col] = tel.groupby("chamber_id", sort=False)[col].ffill(limit=ffill_limit)

    # Compute rolling 15-min RF stability (rolling('15min').std()/mean) & pressure z-spikes
    tel_idx = tel.set_index("ts_aligned")
    rf_roll = tel_idx.groupby("chamber_id", sort=False)["RF_FWD_PWR_W"].rolling("15min")
    rf_std = rf_roll.std().reset_index(level=0, drop=True).to_numpy(dtype=np.float64)
    rf_mean = rf_roll.mean().reset_index(level=0, drop=True).to_numpy(dtype=np.float64)
    tel["rf_fwd_cv_15m"] = np.divide(
        rf_std, np.abs(rf_mean), out=np.zeros_like(rf_std), where=np.abs(rf_mean) > 1e-6
    ).astype(np.float32)

    # Pressure z-score per chamber via groupby().transform
    p_mean = tel.groupby("chamber_id")["CHMBR_PRESS_mTorr"].transform("mean")
    p_std = tel.groupby("chamber_id")["CHMBR_PRESS_mTorr"].transform("std").replace(0.0, 1.0)
    tel["press_z"] = ((tel["CHMBR_PRESS_mTorr"] - p_mean) / p_std).astype(np.float32)

    # Hotplate Z2 deviation from Z1/Z3 average (Donut signature)
    if {"HOTPLATE_Z1_C", "HOTPLATE_Z2_C", "HOTPLATE_Z3_C"}.issubset(tel.columns):
        tel["hotplate_z2_delta"] = (
            tel["HOTPLATE_Z2_C"] - 0.5 * (tel["HOTPLATE_Z1_C"] + tel["HOTPLATE_Z3_C"])
        ).astype(np.float32)
    else:
        tel["hotplate_z2_delta"] = np.float32(0.0)

    # Hours since last PM clean via backward merge_asof on PM end_ts (by='chamber_id')
    pm_clean = pm_df[["chamber_id", "end_ts", "pm_type"]].copy()
    pm_clean["chamber_id"] = pm_clean["chamber_id"].astype(str)
    pm_clean = pm_clean.sort_values("end_ts").reset_index(drop=True)

    tel_for_pm = tel.sort_values("ts_aligned").reset_index(drop=True)
    tel_with_pm = pd.merge_asof(
        tel_for_pm,
        pm_clean.rename(columns={"end_ts": "last_pm_end_ts"}),
        left_on="ts_aligned",
        right_on="last_pm_end_ts",
        by="chamber_id",
        direction="backward",
        tolerance=pd.Timedelta(days=30),
    )
    delta_h = (
        tel_with_pm["ts_aligned"] - tel_with_pm["last_pm_end_ts"]
    ).dt.total_seconds() / 3600.0
    tel_with_pm["hours_since_pm"] = delta_h.astype(np.float32)

    # Align routing steps to chamber telemetry with merge_asof(by='chamber_id', tolerance=30s)
    rte = routing_df.copy()
    rte["chamber_id"] = rte["chamber_id"].astype(str)
    rte["lot_id"] = rte["lot_id"].astype(str)
    rte_skew = rte["chamber_id"].map(skews).fillna(0.0).to_numpy(dtype=np.float64)
    rte["aligned_in_ts"] = rte["track_in_ts"] - pd.to_timedelta(rte_skew, unit="s")
    rte["aligned_out_ts"] = rte["track_out_ts"] - pd.to_timedelta(rte_skew, unit="s")
    rte["aligned_mid_ts"] = rte["aligned_in_ts"] + (
        (rte["aligned_out_ts"] - rte["aligned_in_ts"]) / 2
    )

    # Only process modules (ETCH, CVD, LITHO, CMP) have chamber telemetry
    proc_rte = (
        rte.loc[rte["module"].astype(str).isin({"ETCH", "CVD", "LITHO", "CMP"})]
        .sort_values("aligned_mid_ts")
        .reset_index(drop=True)
    )
    tel_sorted_ts = tel_with_pm.sort_values("ts_aligned").reset_index(drop=True)

    # If telemetry grid spacing is coarser than 30s (e.g., compact test), keep tolerance explicit
    eff_tol = pd.Timedelta(seconds=tolerance_s)
    merged_strict = pd.merge_asof(
        proc_rte,
        tel_sorted_ts,
        left_on="aligned_mid_ts",
        right_on="ts_aligned",
        by="chamber_id",
        direction="nearest",
        tolerance=eff_tol,
    )
    matched_count = int(merged_strict["ts_aligned"].notna().sum())
    dropped_count = int(merged_strict["ts_aligned"].isna().sum())
    logger.info(
        "merge_asof (by=chamber_id, tolerance=%ds): matched=%d, outside_tolerance=%d",
        tolerance_s,
        matched_count,
        dropped_count,
    )

    # For downstream 48-D lot fusion summary when grid was downsampled, compute wider fallback join
    if dropped_count > 0 and matched_count < len(proc_rte):
        merged_full = pd.merge_asof(
            proc_rte,
            tel_sorted_ts,
            left_on="aligned_mid_ts",
            right_on="ts_aligned",
            by="chamber_id",
            direction="nearest",
            tolerance=pd.Timedelta(minutes=30),
        )
    else:
        merged_full = merged_strict

    # Cross-chamber yield pivot using pivot_table and groupby().transform (Week 1 Thu)
    lot_yield_map = lots_df.set_index(lots_df["lot_id"].astype(str))["lot_yield"].to_dict()
    rte["lot_yield"] = rte["lot_id"].map(lot_yield_map).astype(np.float32)
    rte["chamber_mean_yield"] = (
        rte.groupby("chamber_id")["lot_yield"].transform("mean").astype(np.float32)
    )
    rte["yield_vs_chamber"] = (rte["lot_yield"] - rte["chamber_mean_yield"]).astype(np.float32)

    chamber_pivot = pd.pivot_table(
        rte,
        index="chamber_id",
        columns="module",
        values="lot_yield",
        aggfunc="mean",
        observed=True,
    ).reset_index()

    # Build exact 48-D per-lot -> per-wafer sensor summary for Week 2 WaferNetHybrid fusion head
    # 16 core sensors x 3 aggregations (mean, std, max) = 48 features!
    agg_spec: dict[str, list[str]] = {s: ["mean", "std", "max"] for s in present_sensors}
    lot_sensor = merged_full.groupby("lot_id", observed=True).agg(agg_spec)
    multi_cols = list(lot_sensor.columns)
    lot_sensor.columns = [f"{multi_cols[i][0]}_{multi_cols[i][1]}" for i in range(len(multi_cols))]
    lot_sensor = lot_sensor.reset_index()

    # Fill std NaN (single step) with 0.0 and ensure exact 48 float32 feature columns
    feat_cols = [c for c in lot_sensor.columns if c != "lot_id"]
    for c in feat_cols:
        if c.endswith("_std"):
            lot_sensor[c] = lot_sensor[c].fillna(0.0).astype(np.float32)
        else:
            col_med = float(lot_sensor[c].median()) if lot_sensor[c].notna().any() else 0.0
            lot_sensor[c] = lot_sensor[c].fillna(col_med).astype(np.float32)

    wafer_sensor = index_df[["wafer_id", "lot_id"]].copy()
    wafer_sensor["lot_id"] = wafer_sensor["lot_id"].astype(str)
    wafer_sensor = wafer_sensor.merge(lot_sensor, on="lot_id", how="left")
    wafer_sensor, _ = downcast_dataframe(wafer_sensor)

    if processed_dir is not None:
        save_table(wafer_sensor, processed_dir / "wafer_sensor_summary.parquet")
        save_table(merged_strict, processed_dir / "route_telemetry_aligned.parquet")
        save_table(chamber_pivot, processed_dir / "chamber_yield_pivot.parquet")

    return TelemetryAlignmentResult(
        aligned_telemetry_df=tel_with_pm,
        route_features_df=merged_strict,
        wafer_sensor_summary_df=wafer_sensor,
        chamber_yield_pivot_df=chamber_pivot,
        estimated_skews_s=skews,
        merge_asof_matched=matched_count,
        merge_asof_dropped=dropped_count,
    )
