"""Seeded, vectorised Fab Context Builder linking WM-811K lots and SECOM telemetry (Sec 4.4)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from waferguard.config import load_yaml_config
from waferguard.core.logging import get_logger
from waferguard.data.loaders import downcast_dataframe, save_table

logger = get_logger(__name__)

# Fixed 14-step front-end semiconductor route (PRD Section 4.4)
ROUTE_TEMPLATE: tuple[tuple[str, str], ...] = (
    ("LITHO_WELL", "LITHO"),
    ("ETCH_STI", "ETCH"),
    ("CVD_STI_OX", "CVD"),
    ("CMP_STI", "CMP"),
    ("LITHO_GATE", "LITHO"),
    ("ETCH_POLY", "ETCH"),
    ("CVD_SPACER", "CVD"),
    ("INSP_GATE", "INSP"),
    ("LITHO_M1", "LITHO"),
    ("ETCH_M1", "ETCH"),
    ("CVD_OX", "CVD"),
    ("CMP_W", "CMP"),
    ("INSP_PARTICLE", "INSP"),
    ("EWS_SORT", "TEST"),
)

CHAMBER_POOLS: dict[str, tuple[str, ...]] = {
    "ETCH": ("ETCH-01A", "ETCH-02A", "ETCH-03B", "ETCH-05A", "ETCH-07B", "ETCH-08B"),
    "CVD": ("CVD-01A", "CVD-02B", "CVD-03A", "CVD-04B"),
    "LITHO": ("LITHO-01A", "LITHO-02A", "LITHO-03B", "LITHO-04B"),
    "CMP": ("CMP-01", "CMP-02", "CMP-03", "CMP-04"),
    "INSP": ("INSP-11", "INSP-12"),
    "TEST": ("TEST-01", "TEST-02"),
}

SIGNATURE_TO_MODULE: dict[str, str] = {
    "Edge-Ring": "ETCH",
    "Edge-Loc": "ETCH",
    "Center": "CVD",
    "Donut": "LITHO",
    "Scratch": "CMP",
    "Loc": "CVD",
}


@dataclass(frozen=True)
class FabContextArtifacts:
    """Linked fab context tables and true clock offsets."""

    lots_df: pd.DataFrame
    routing_df: pd.DataFrame
    telemetry_df: pd.DataFrame
    pm_df: pd.DataFrame
    true_clock_offsets_s: dict[str, int]
    investigations: list[dict[str, Any]]
    memory_before_mb: float
    memory_after_mb: float
    memory_reduction_pct: float


def _dominant_non_none(series: pd.Series) -> str:
    """Return most frequent defect class in a lot (or ``none`` if all wafers are normal)."""
    counts = series.astype(str).value_counts()
    defects = counts.drop(labels=["none"], errors="ignore")
    if len(defects) > 0 and int(defects.iloc[0]) >= max(1, int(0.15 * len(series))):
        return str(defects.index[0])
    return "none"


def build_fab_context(
    index_df: pd.DataFrame,
    secom_df: pd.DataFrame,
    sensor_map_path: Path,
    processed_dir: Path,
    eval_sets_dir: Path,
    seed: int = 2026,
    sample_interval_s: int = 10,
    max_telemetry_days: float | None = None,
) -> FabContextArtifacts:
    """Link WM-811K wafer lots with SECOM sensor signals, routing, drift windows, and PM logs.

    All random draws use ``np.random.default_rng(seed)`` and DataFrame transformations are
    fully vectorised with zero row-wise Pandas loops.

    Args:
        index_df: Wafer index DataFrame from ``build_wafer_memmap``.
        secom_df: UCI SECOM DataFrame from ``load_secom`` or ``generate_synthetic_secom``.
        sensor_map_path: Path to ``configs/sensor_map.yaml``.
        processed_dir: Output root directory (``data/processed``).
        eval_sets_dir: Directory for ``eval_sets/investigations.jsonl`` (60 cases).
        seed: Deterministic seed (PRD: 2026).
        sample_interval_s: Telemetry sampling interval in seconds (PRD: 10 s).
        max_telemetry_days: Optional shorter calendar span for rapid unit/smoke tests.

    Returns:
        ``FabContextArtifacts`` containing all linked DataFrames and ground-truth offsets.
    """
    rng = np.random.default_rng(seed)
    sensor_cfg = load_yaml_config(sensor_map_path)
    sensors_spec: dict[str, dict[str, Any]] = sensor_cfg["sensors"]
    sensor_names = list(sensors_spec.keys())

    # 1. Aggregate wafer_lots table from wafer_maps_index
    lot_agg = (
        index_df.groupby("lot_id", observed=True)
        .agg(
            n_wafers=("wafer_id", "count"),
            mean_fail_ratio=("fail_ratio", "mean"),
            mean_die_size=("die_size", "mean"),
            dominant_pattern=("failure_type", _dominant_non_none),
        )
        .reset_index()
    )
    lot_agg = lot_agg.sort_values("lot_id").reset_index(drop=True)
    n_lots = len(lot_agg)

    die_sz = lot_agg["mean_die_size"].to_numpy(dtype=np.float64)
    q1, q2 = np.quantile(die_sz, [0.33, 0.67]) if n_lots >= 3 else (600.0, 1000.0)
    product = np.where(die_sz <= q1, "DRAM-A", np.where(die_sz <= q2, "DRAM-B", "LOGIC-C"))

    calendar_days = max_telemetry_days if max_telemetry_days is not None else 60.0
    base_start = pd.Timestamp("2026-10-15 00:00:00", tz="Asia/Seoul")
    offsets_sec = np.linspace(0.0, max(1.0, calendar_days - 3.0) * 86400.0, n_lots)
    start_ns = base_start.value + (offsets_sec * 1e9).astype(np.int64)
    start_ts = pd.to_datetime(start_ns, utc=True).tz_convert("Asia/Seoul")

    # 2. Build 14-step routing table (vectorised across all lots)
    n_steps = len(ROUTE_TEMPLATE)
    step_durs_s = rng.integers(2 * 3600, 6 * 3600, size=(n_lots, n_steps), dtype=np.int64)
    cum_out_s = np.cumsum(step_durs_s, axis=1)
    cum_in_s = cum_out_s - step_durs_s

    # Per-tool clock skew up to +-90 seconds (PRD Section 4.4 & 5.6)
    all_chambers = [c for pool in CHAMBER_POOLS.values() for c in pool]
    true_clock_offsets_s: dict[str, int] = {
        ch: int(rng.integers(-90, 91)) for ch in all_chambers
    }

    # Assign chambers vectorised per step
    lot_id_arr = lot_agg["lot_id"].astype(str).to_numpy()
    dom_pat_arr = lot_agg["dominant_pattern"].astype(str).to_numpy()

    step_chambers = np.empty((n_lots, n_steps), dtype=object)
    for s_idx, (_sname, mod) in enumerate(ROUTE_TEMPLATE):
        pool = CHAMBER_POOLS[mod]
        picks = rng.integers(0, len(pool), size=n_lots)
        step_chambers[:, s_idx] = np.asarray(pool, dtype=object)[picks]

    # Assign root-cause chamber for defect lots & induce cohort elevation on adjacent lots
    root_cause_chamber = np.full(n_lots, "", dtype=object)
    root_cause_module = np.full(n_lots, "", dtype=object)
    root_cause_ts_ns = np.zeros(n_lots, dtype=np.int64)

    for s_idx, (_sname, mod) in enumerate(ROUTE_TEMPLATE):
        # Match lots whose dominant pattern belongs to this module (pick latest upstream step)
        match_pats = [p for p, m in SIGNATURE_TO_MODULE.items() if m == mod]
        if not match_pats:
            continue
        mask = np.isin(dom_pat_arr, match_pats)
        root_cause_chamber[mask] = step_chambers[mask, s_idx]
        root_cause_module[mask] = mod
        root_cause_ts_ns[mask] = start_ns[mask] + (
            ((cum_in_s[mask, s_idx] + cum_out_s[mask, s_idx]) // 2) * 1_000_000_000
        )

    # Flatten routing table into DataFrame
    lot_rep = np.repeat(lot_id_arr, n_steps)
    seq_rep = np.tile(np.arange(1, n_steps + 1, dtype=np.int16), n_lots)
    sname_rep = np.tile(np.asarray([s[0] for s in ROUTE_TEMPLATE], dtype=object), n_lots)
    mod_rep = np.tile(np.asarray([s[1] for s in ROUTE_TEMPLATE], dtype=object), n_lots)
    ch_rep = step_chambers.ravel()

    in_ns = (start_ns[:, None] + cum_in_s * 1_000_000_000).ravel()
    out_ns = (start_ns[:, None] + cum_out_s * 1_000_000_000).ravel()
    skew_rep_ns = (
        pd.Series(ch_rep).map(true_clock_offsets_s).to_numpy(dtype=np.int64) * 1_000_000_000
    )

    routing_df = pd.DataFrame(
        {
            "lot_id": pd.Series(lot_rep, dtype="category"),
            "step_seq": seq_rep,
            "step_name": pd.Series(sname_rep, dtype="category"),
            "module": pd.Series(mod_rep, dtype="category"),
            "chamber_id": pd.Series(ch_rep, dtype="category"),
            "track_in_ts": pd.to_datetime(in_ns + skew_rep_ns, utc=True).tz_convert("Asia/Seoul"),
            "track_out_ts": pd.to_datetime(out_ns + skew_rep_ns, utc=True).tz_convert("Asia/Seoul"),
            "mes_in_ts": pd.to_datetime(in_ns, utc=True).tz_convert("Asia/Seoul"),
            "mes_out_ts": pd.to_datetime(out_ns, utc=True).tz_convert("Asia/Seoul"),
        }
    )

    test_ns = start_ns + cum_out_s[:, -1] * 1_000_000_000
    lots_df = pd.DataFrame(
        {
            "lot_id": lot_agg["lot_id"].astype("string"),
            "product": pd.Series(product, dtype="category"),
            "n_wafers": np.minimum(lot_agg["n_wafers"].to_numpy(), 25).astype(np.int8),
            "start_ts": start_ts,
            "test_ts": pd.to_datetime(test_ns, utc=True).tz_convert("Asia/Seoul"),
            "lot_yield": (1.0 - lot_agg["mean_fail_ratio"].to_numpy(dtype=np.float32)).astype(
                np.float32
            ),
            "dominant_pattern": lot_agg["dominant_pattern"].astype("category"),
        }
    )

    # 3. Standardize 15 SECOM columns mapped in configs/sensor_map.yaml
    secom_z: dict[str, np.ndarray[Any, np.dtype[np.float32]]] = {}
    for s_name, spec in sensors_spec.items():
        col_idx = int(spec["secom_col"])
        col_key = f"s_{col_idx}"
        if col_key in secom_df.columns:
            raw_v = pd.to_numeric(secom_df[col_key], errors="coerce").to_numpy(dtype=np.float64)
        else:
            raw_v = rng.normal(0.0, 1.0, size=len(secom_df))
        med = float(np.nanmedian(raw_v)) if np.isfinite(raw_v).any() else 0.0
        std = float(np.nanstd(raw_v)) if np.isfinite(raw_v).any() else 1.0
        std = std if std > 1e-6 else 1.0
        z = np.clip((np.where(np.isfinite(raw_v), raw_v, med) - med) / std, -4.0, 4.0)
        secom_z[s_name] = z.astype(np.float32)

    # 4. Generate exact 10-second event-window telemetry + PM logs + drift + clock offsets
    t_min_ns = int(in_ns.min()) - 1800 * 1_000_000_000
    t_max_ns = int(out_ns.max()) + 1800 * 1_000_000_000
    step_ns = int(sample_interval_s) * 1_000_000_000
    sec_ns = 1_000_000_000
    mid_ns = (in_ns + out_ns) // 2

    process_chambers = [
        ch
        for mod in ("ETCH", "CVD", "LITHO", "CMP")
        for ch in CHAMBER_POOLS[mod]
    ]

    pm_rows: list[dict[str, Any]] = []
    tel_frames: list[pd.DataFrame] = []
    pm_seq = 1

    # Pre-group root-cause events and step midpoints by chamber
    rc_events_by_ch: dict[str, list[tuple[int, str]]] = {}
    for ch_val, pat_val, ts_val in zip(
        root_cause_chamber, dom_pat_arr, root_cause_ts_ns, strict=True
    ):
        if ch_val:
            rc_events_by_ch.setdefault(str(ch_val), []).append((int(ts_val), str(pat_val)))

    mids_by_ch: dict[str, np.ndarray[Any, np.dtype[np.int64]]] = {}
    for chamber in process_chambers:
        ch_m = ch_rep == chamber
        mids_by_ch[chamber] = np.sort(mid_ns[ch_m])

    # Exact 10s local offset windows around every step midpoint (-15m..+2m) and PM (-5m..+6m)
    step_win_offsets = np.arange(-900, 121, sample_interval_s, dtype=np.int64) * sec_ns
    pm_win_offsets = np.arange(-300, 361, sample_interval_s, dtype=np.int64) * sec_ns
    n_secom = len(secom_df)

    for ch_idx, chamber in enumerate(process_chambers):
        offset_s = true_clock_offsets_s[chamber]
        pm_end_times_ns = np.linspace(
            t_min_ns + int(0.15 * (t_max_ns - t_min_ns)),
            t_min_ns + int(0.80 * (t_max_ns - t_min_ns)),
            3,
            dtype=np.int64,
        )
        # Snap PM ends to nearest 10s boundary on MES clock
        pm_end_times_ns = (pm_end_times_ns // step_ns) * step_ns

        grid_parts: list[np.ndarray[Any, np.dtype[np.int64]]] = [
            (pm_end_times_ns[:, None] + pm_win_offsets[None, :]).ravel()
        ]
        ch_mids = mids_by_ch[chamber]
        if len(ch_mids) > 0:
            snapped = (ch_mids // step_ns) * step_ns
            # Cap dense windows per chamber if dataset is huge while keeping every midpoint exact
            if len(snapped) > 250:
                grid_parts.append(snapped)
                grid_parts.append(snapped - step_ns)
                grid_parts.append(snapped + step_ns)
            else:
                grid_parts.append((snapped[:, None] + step_win_offsets[None, :]).ravel())

        mes_grid_ns = np.unique(np.concatenate(grid_parts))
        n_ticks = len(mes_grid_ns)
        local_grid_ns = mes_grid_ns + offset_s * sec_ns

        # Sequence SECOM signals along chamber timeline
        secom_idx = (np.arange(n_ticks) + ch_idx * 97) % max(n_secom, 1)
        data_dict: dict[str, Any] = {
            "chamber_id": pd.Categorical([chamber] * n_ticks, categories=process_chambers),
            "ts": pd.to_datetime(local_grid_ns, utc=True).tz_convert("Asia/Seoul"),
        }
        for s_name in sensor_names:
            sp = float(sensors_spec[s_name]["setpoint"])
            sd = float(sensors_spec[s_name]["std"])
            vals = sp + sd * secom_z[s_name][secom_idx]
            data_dict[s_name] = vals.astype(np.float32)

        rf_hours = np.linspace(40.0, 440.0, n_ticks, dtype=np.float32)

        for p_k, p_end_ns in enumerate(pm_end_times_ns):
            p_start_ns = int(p_end_ns) - 3600 * sec_ns
            pm_type = ("WET_CLEAN", "DRY_CLEAN", "PART_SWAP")[p_k % 3]
            after_pm = mes_grid_ns >= p_end_ns
            if pm_type == "WET_CLEAN" and np.any(after_pm):
                first_idx = int(np.argmax(after_pm))
                rf_hours[after_pm] = np.maximum(0.0, rf_hours[after_pm] - rf_hours[first_idx])

            # Sharp chamber pressure step right at MES p_end_ns (detected by skew.py)
            step_mask = (mes_grid_ns >= p_end_ns) & (mes_grid_ns <= p_end_ns + 300 * sec_ns)
            data_dict["CHMBR_PRESS_mTorr"][step_mask] += np.float32(7.5)

            note = (
                "Replaced focus ring and ran 30 min plasma seasoning; verify edge uniformity."
                if chamber.startswith("ETCH")
                else "Completed scheduled PM clean and leak check; pressure nominal."
            )
            pm_rows.append(
                {
                    "pm_id": f"PM-{chamber}-{pm_seq:04d}",
                    "chamber_id": chamber,
                    "pm_type": pm_type,
                    "start_ts": pd.Timestamp(p_start_ns, tz="UTC").tz_convert("Asia/Seoul"),
                    "end_ts": pd.Timestamp(int(p_end_ns), tz="UTC").tz_convert("Asia/Seoul"),
                    "parts_replaced": "focus_ring" if pm_type == "PART_SWAP" else "",
                    "technician_note": note,
                }
            )
            pm_seq += 1

        # Apply physical fault-signature drift windows around root-cause events (2-8 h)
        for ev_ts_ns, ev_pat in rc_events_by_ch.get(chamber, []):
            half_win_ns = int(rng.integers(2, 5)) * 3600 * 1_000_000_000
            ev_mask = (mes_grid_ns >= ev_ts_ns - half_win_ns) & (
                mes_grid_ns <= ev_ts_ns + half_win_ns
            )
            n_ev = int(ev_mask.sum())
            if n_ev == 0:
                continue
            if ev_pat in {"Edge-Ring", "Edge-Loc"}:
                osc = (26.0 * np.sin(np.linspace(0.0, 12.0 * np.pi, n_ev))).astype(np.float32)
                data_dict["RF_FWD_PWR_W"][ev_mask] += osc
                data_dict["RF_REFL_PWR_W"][ev_mask] += np.float32(9.5)
                rf_hours[ev_mask] = np.maximum(rf_hours[ev_mask], np.float32(410.0))
            elif ev_pat == "Center":
                data_dict["SHOWERHEAD_TEMP_C"][ev_mask] += np.float32(5.2)
                data_dict["CHMBR_PRESS_mTorr"][ev_mask] += np.float32(3.8)
            elif ev_pat == "Donut":
                data_dict["HOTPLATE_Z2_C"][ev_mask] += np.float32(1.15)
            elif ev_pat == "Scratch":
                data_dict["CMP_DOWNFORCE_psi"][ev_mask] += np.float32(0.95)
                data_dict["ROBOT_ARM_VIB_g"][ev_mask] += np.float32(0.11)
            elif ev_pat == "Loc":
                data_dict["CHMBR_PRESS_mTorr"][ev_mask] += np.float32(4.5)

        # Inject 0.5% sensor dropouts as true NaN (never zero-fill, Section 4.4-4.5)
        for s_name in sensor_names:
            drop_mask = rng.random(n_ticks) < 0.005
            arr_s = data_dict[s_name]
            arr_s[drop_mask] = np.nan
            data_dict[s_name] = arr_s

        data_dict["RF_HOURS"] = rf_hours.astype(np.float32)
        ch_df = pd.DataFrame(data_dict)
        tel_frames.append(ch_df)

        # Partition chamber telemetry by chamber_id under data/processed/chamber_telemetry/
        part_dir = processed_dir / "chamber_telemetry" / f"chamber_id={chamber}"
        save_table(ch_df.drop(columns=["chamber_id"]), part_dir / "part-0.parquet")

    telemetry_df = pd.concat(tel_frames, ignore_index=True)
    pm_df = pd.DataFrame(pm_rows)

    # Downcast & measure memory savings (PRD Week 1 Gate: >= 60% savings)
    raw_combined = pd.concat(
        [
            lots_df.astype({"lot_id": "object", "product": "object", "dominant_pattern": "object"})
            .assign(
                n_wafers=lots_df["n_wafers"].astype(np.int64),
                lot_yield=lots_df["lot_yield"].astype(np.float64),
            ),
        ],
        ignore_index=True,
    )
    tel_raw_mb = float(
        telemetry_df.assign(chamber_id=telemetry_df["chamber_id"].astype(object))
        .astype({s: np.float64 for s in sensor_names + ["RF_HOURS"]})
        .memory_usage(deep=True)
        .sum()
        / (1024.0 * 1024.0)
    )
    rte_raw_mb = float(
        routing_df.astype(
            {
                "lot_id": object,
                "step_name": object,
                "module": object,
                "chamber_id": object,
                "step_seq": np.int64,
            }
        )
        .memory_usage(deep=True)
        .sum()
        / (1024.0 * 1024.0)
    )
    lots_raw_mb = float(raw_combined.memory_usage(deep=True).sum() / (1024.0 * 1024.0))

    lots_df, _ = downcast_dataframe(lots_df)
    routing_df, _ = downcast_dataframe(routing_df)
    telemetry_df, _ = downcast_dataframe(telemetry_df)
    pm_df, _ = downcast_dataframe(pm_df)

    after_mb = float(
        (
            lots_df.memory_usage(deep=True).sum()
            + routing_df.memory_usage(deep=True).sum()
            + telemetry_df.memory_usage(deep=True).sum()
        )
        / (1024.0 * 1024.0)
    )
    before_mb = tel_raw_mb + rte_raw_mb + lots_raw_mb
    red_pct = round(100.0 * (before_mb - after_mb) / max(before_mb, 1e-6), 2)

    save_table(lots_df, processed_dir / "wafer_lots.parquet")
    save_table(routing_df, processed_dir / "tool_routing_steps.parquet")
    save_table(pm_df, processed_dir / "pm_maintenance_logs.parquet")

    # 5. Build 60-case balanced investigation evaluation set (root-cause hidden from agent)
    defect_indices = np.where(root_cause_chamber != "")[0]
    investigations: list[dict[str, Any]] = []
    if len(defect_indices) > 0:
        for case_num in range(60):
            idx = int(defect_indices[case_num % len(defect_indices)])
            lid = str(lot_id_arr[idx])
            lot_wids = (
                index_df.loc[index_df["lot_id"].astype(str) == lid, "wafer_id"]
                .astype(str)
                .tolist()
            )
            insp_chamber = str(step_chambers[idx, -2])
            investigations.append(
                {
                    "case_id": f"EXC-2026-1207-{case_num + 1:04d}",
                    "lot_id": lid,
                    "wafer_ids": lot_wids[:25],
                    "signature": str(dom_pat_arr[idx]),
                    "detected_at_tool": insp_chamber,
                    "detected_ts": str(lots_df.loc[idx, "test_ts"]),
                    "ground_truth_chamber": str(root_cause_chamber[idx]),
                    "ground_truth_module": str(root_cause_module[idx]),
                }
            )
    eval_sets_dir.mkdir(parents=True, exist_ok=True)
    (eval_sets_dir / "investigations.jsonl").write_text(
        "\n".join(json.dumps(item) for item in investigations) + "\n", encoding="utf-8"
    )

    logger.info(
        "Built fab context: %d lots, %d route steps, %d telemetry rows, %d PM logs "
        "(memory %.2f -> %.2f MB, -%.2f%%)",
        len(lots_df),
        len(routing_df),
        len(telemetry_df),
        len(pm_df),
        before_mb,
        after_mb,
        red_pct,
    )
    return FabContextArtifacts(
        lots_df=lots_df,
        routing_df=routing_df,
        telemetry_df=telemetry_df,
        pm_df=pm_df,
        true_clock_offsets_s=true_clock_offsets_s,
        investigations=investigations,
        memory_before_mb=round(before_mb, 3),
        memory_after_mb=round(after_mb, 3),
        memory_reduction_pct=red_pct,
    )
