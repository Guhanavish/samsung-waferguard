"""Schema, lot-disjoint split, zero-day isolation, and memmap validation checks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from waferguard.data.loaders import ZERO_DAY_CLASSES


def validate_wafer_index_and_memmap(index_df: pd.DataFrame, memmap_path: Path) -> None:
    """Validate wafer index schema, lot-disjoint splits, zero-day holdout, and memmap shape.

    Raises:
        ValueError: If any PRD Section 4.2 or 4.3 invariant is violated.
    """
    required_cols = {
        "wafer_id",
        "lot_id",
        "row",
        "failure_type",
        "split",
        "die_count",
        "fail_ratio",
        "orig_h",
        "orig_w",
    }
    missing = required_cols - set(index_df.columns)
    if missing:
        raise ValueError(f"wafer_maps_index missing columns: {sorted(missing)}")

    if not memmap_path.exists():
        raise ValueError(f"Memmap file missing: {memmap_path}")

    mm = np.load(memmap_path, mmap_mode="r")
    if mm.dtype != np.uint8 or mm.shape != (len(index_df), 3, 64, 64):
        raise ValueError(
            f"Memmap shape/dtype mismatch: got {mm.shape} {mm.dtype}, "
            f"expected ({len(index_df)}, 3, 64, 64) uint8"
        )

    # Zero-day classes must NEVER appear in train/val/test
    non_zd = index_df.loc[index_df["split"].astype(str) != "zero_day"]
    leaked_zd = non_zd["failure_type"].astype(str).isin(ZERO_DAY_CLASSES)
    if bool(leaked_zd.any()):
        raise ValueError("Zero-day classes (Near-full/Random) leaked into train/val/test!")

    # Lot-disjointness: no lot_id may appear in more than one of {train, val, test}
    train_lots = set(index_df.loc[index_df["split"] == "train", "lot_id"].astype(str))
    val_lots = set(index_df.loc[index_df["split"] == "val", "lot_id"].astype(str))
    test_lots = set(index_df.loc[index_df["split"] == "test", "lot_id"].astype(str))
    if (train_lots & val_lots) or (train_lots & test_lots) or (val_lots & test_lots):
        raise ValueError("Lot leakage detected across train/val/test splits!")


def validate_routing_and_telemetry(
    lots_df: pd.DataFrame, routing_df: pd.DataFrame, telemetry_df: pd.DataFrame
) -> None:
    """Validate foreign-key integrity and non-empty sensor tables."""
    lot_set = set(lots_df["lot_id"].astype(str))
    route_lots = set(routing_df["lot_id"].astype(str))
    if not route_lots.issubset(lot_set):
        raise ValueError("tool_routing_steps contains unknown lot_id values.")
    if telemetry_df.empty:
        raise ValueError("chamber_telemetry is empty.")
    required_sensors = {
        "RF_FWD_PWR_W",
        "CHMBR_PRESS_mTorr",
        "SHOWERHEAD_TEMP_C",
        "HOTPLATE_Z2_C",
        "CMP_DOWNFORCE_psi",
        "ROBOT_ARM_VIB_g",
        "RF_HOURS",
    }
    missing = required_sensors - set(telemetry_df.columns)
    if missing:
        raise ValueError(f"chamber_telemetry missing sensor columns: {sorted(missing)}")
