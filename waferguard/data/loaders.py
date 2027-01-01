"""Raw dataset loaders (WM-811K LSWMD.pkl, UCI SECOM), synthetic generator, and Parquet I/O."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from waferguard.core.logging import get_logger

logger = get_logger(__name__)

KNOWN_CLASSES: tuple[str, ...] = (
    "Center",
    "Donut",
    "Edge-Loc",
    "Edge-Ring",
    "Loc",
    "Scratch",
    "none",
)
ZERO_DAY_CLASSES: tuple[str, ...] = ("Near-full", "Random")
ALL_CLASSES: tuple[str, ...] = KNOWN_CLASSES + ZERO_DAY_CLASSES


@dataclass(frozen=True)
class MemoryReport:
    """Before/after memory footprint from Arrow/category downcasting."""

    before_mb: float
    after_mb: float
    reduction_pct: float


def save_table(df: pd.DataFrame, path: Path) -> Path:
    """Write a DataFrame to Parquet (falls back to pickle if pyarrow is absent).

    Args:
        df: DataFrame to persist.
        path: Target ``.parquet`` path.

    Returns:
        Actual written file path.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        df.to_parquet(path, index=False)
        return path
    except ImportError:
        alt = path.with_suffix(".pkl")
        df.to_pickle(alt)
        logger.warning("pyarrow unavailable; wrote pickle fallback to %s", alt)
        return alt


def read_table(path: Path) -> pd.DataFrame:
    """Load a DataFrame saved by ``save_table`` (supports Parquet or pickle fallback)."""
    if path.exists():
        return pd.read_parquet(path)
    alt = path.with_suffix(".pkl")
    if alt.exists():
        loaded: Any = pd.read_pickle(alt)
        if not isinstance(loaded, pd.DataFrame):
            raise TypeError(f"Expected DataFrame in {alt}")
        return loaded
    raise FileNotFoundError(f"Table not found at {path} or {alt}")


def downcast_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, MemoryReport]:
    """Downcast floats/ints and convert low-cardinality strings to category (Section 7 W1).

    Args:
        df: Input DataFrame.

    Returns:
        Tuple of ``(optimized_df, MemoryReport)``.
    """
    before_bytes = int(df.memory_usage(deep=True).sum())
    out = df.copy()

    for col in out.columns:
        s = out[col]
        if pd.api.types.is_float_dtype(s):
            out[col] = s.astype(np.float32)
        elif pd.api.types.is_integer_dtype(s) and not pd.api.types.is_bool_dtype(s):
            c_min = int(s.min()) if len(s) > 0 else 0
            c_max = int(s.max()) if len(s) > 0 else 0
            if -128 <= c_min and c_max <= 127:
                out[col] = s.astype(np.int8)
            elif -32768 <= c_min and c_max <= 32767:
                out[col] = s.astype(np.int16)
            elif -2_147_483_648 <= c_min and c_max <= 2_147_483_647:
                out[col] = s.astype(np.int32)
        elif pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s):
            n_unique = int(s.nunique(dropna=True))
            if len(s) > 0 and n_unique / len(s) <= 0.5:
                out[col] = s.astype("category")

    after_bytes = int(out.memory_usage(deep=True).sum())
    before_mb = round(before_bytes / (1024.0 * 1024.0), 4)
    after_mb = round(after_bytes / (1024.0 * 1024.0), 4)
    red = round(100.0 * (before_bytes - after_bytes) / max(before_bytes, 1), 2)
    return out, MemoryReport(before_mb=before_mb, after_mb=after_mb, reduction_pct=red)


def _extract_wm811k_label(val: Any) -> str:
    """Clean nested WM-811K array cell values such as ``[['Edge-Ring']]`` or ``[]``."""
    cur = val
    while isinstance(cur, (np.ndarray, list, tuple)):
        if len(cur) == 0:
            return ""
        cur = cur[0]
    text = str(cur).strip()
    return "" if text.lower() in {"", "nan", "none_empty"} else text


def load_wm811k(raw_path: Path, labelled_only: bool = True) -> pd.DataFrame:
    """Load and clean the Kaggle WM-811K ``LSWMD.pkl`` dataset (PRD Section 4.1).

    Normalises nested ``failureType`` / ``trianTestLabel`` arrays, cleans ``lotName``
    and ``waferIndex``, and optionally keeps only labelled maps (~172,950 rows).

    Args:
        raw_path: Path to ``data/raw/LSWMD.pkl``.
        labelled_only: If True, filter to rows with non-empty ``failure_type``.

    Returns:
        Cleaned DataFrame with ``wafer_map``, ``lot_id``, ``wafer_index``,
        ``die_size``, and ``failure_type``.
    """
    if not raw_path.exists():
        raise FileNotFoundError(
            f"WM-811K file not found at {raw_path}. "
            "Download from https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map"
        )
    df = pd.read_pickle(raw_path)
    if not isinstance(df, pd.DataFrame):
        raise TypeError("LSWMD.pkl did not deserialize to a pandas DataFrame.")

    # Vectorised extraction via list comprehensions over underlying arrays (zero iterrows)
    failure_types = [_extract_wm811k_label(v) for v in df["failureType"].to_numpy()]
    lot_names = [str(v).strip() for v in df["lotName"].to_numpy()]
    wafer_indices = pd.to_numeric(df["waferIndex"], errors="coerce").fillna(1).astype(np.int32)
    die_sizes = pd.to_numeric(df["dieSize"], errors="coerce").fillna(500.0).astype(np.float32)

    cleaned = pd.DataFrame(
        {
            "wafer_map": df["waferMap"].tolist(),
            "lot_id": lot_names,
            "wafer_index": wafer_indices.to_numpy(),
            "die_size": die_sizes.to_numpy(),
            "failure_type": failure_types,
        }
    )
    if labelled_only:
        cleaned = cleaned.loc[cleaned["failure_type"].isin(ALL_CLASSES)].reset_index(drop=True)

    logger.info(
        "Loaded WM-811K: %d rows (%d unique lots)",
        len(cleaned),
        int(cleaned["lot_id"].nunique()),
    )
    return cleaned


def load_secom(
    data_path: Path, labels_path: Path | None = None
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load UCI SECOM sensor table and profile missingness & constant columns (Section 4.1).

    Args:
        data_path: Path to ``data/raw/secom.data`` (whitespace-separated 591 columns).
        labels_path: Optional path to ``data/raw/secom_labels.data``.

    Returns:
        Tuple of ``(secom_df, profile_dict)``.
    """
    if not data_path.exists():
        raise FileNotFoundError(
            f"SECOM file not found at {data_path}. "
            "Download from https://archive.ics.uci.edu/dataset/179/secom"
        )
    df = pd.read_csv(data_path, sep=r"\s+", header=None, na_values=["NaN", "nan"])
    df.columns = [f"s_{i}" for i in range(df.shape[1])]

    nan_rate = df.isna().mean()
    std_vals = df.std(numeric_only=True)
    const_cols = int((std_vals.fillna(0.0) == 0.0).sum())
    profile: dict[str, Any] = {
        "n_runs": int(len(df)),
        "n_features": int(df.shape[1]),
        "overall_missing_pct": round(float(df.isna().mean().mean() * 100.0), 2),
        "cols_gt_20pct_missing": int((nan_rate > 0.20).sum()),
        "constant_columns": const_cols,
    }

    if labels_path is not None and labels_path.exists():
        lab_df = pd.read_csv(labels_path, sep=r"\s+", header=None, names=["label", "date", "time"])
        df["secom_fail"] = (lab_df["label"].to_numpy() == 1).astype(np.int8)
        profile["n_fails"] = int(df["secom_fail"].sum())

    logger.info(
        "Loaded SECOM: %d runs x %d features (missing=%.2f%%, const_cols=%d)",
        profile["n_runs"],
        profile["n_features"],
        profile["overall_missing_pct"],
        const_cols,
    )
    return df, profile


def _make_synthetic_wafer_map(
    pattern: str, h: int, w: int, rng: np.random.Generator
) -> npt.NDArray[np.uint8]:
    """Generate a realistic circular wafer bin map (0=outside, 1=pass, 2=fail) for smoke tests."""
    yy, xx = np.mgrid[0:h, 0:w]
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    r_max = min(cy, cx)
    dx = xx - cx
    dy = cy - yy
    r_hat = np.sqrt(dx * dx + dy * dy) / max(r_max, 1e-6)
    theta = np.arctan2(dy, dx)

    wafer = np.zeros((h, w), dtype=np.uint8)
    inside = r_hat <= 1.0
    wafer[inside] = 1

    # Mild baseline random noise (lower on thin Scratch so linear geometry dominates)
    noise_p = 0.002 if pattern == "Scratch" else 0.015
    noise = (rng.random((h, w)) < noise_p) & inside
    wafer[noise] = 2

    if pattern == "Center":
        mask = (r_hat <= 0.32) & inside & (rng.random((h, w)) < 0.78)
        wafer[mask] = 2
    elif pattern == "Donut":
        mask = (r_hat >= 0.42) & (r_hat <= 0.68) & inside & (rng.random((h, w)) < 0.72)
        wafer[mask] = 2
    elif pattern == "Edge-Ring":
        mask = (r_hat >= 0.84) & inside & (rng.random((h, w)) < 0.82)
        wafer[mask] = 2
    elif pattern == "Edge-Loc":
        angle0 = float(rng.uniform(-np.pi, np.pi))
        d_ang = np.abs(np.arctan2(np.sin(theta - angle0), np.cos(theta - angle0)))
        mask = (r_hat >= 0.76) & (d_ang < 0.45) & inside & (rng.random((h, w)) < 0.80)
        wafer[mask] = 2
    elif pattern == "Loc":
        angle0 = float(rng.uniform(-np.pi, np.pi))
        rad0 = float(rng.uniform(0.25, 0.65))
        cx0 = rad0 * np.cos(angle0)
        cy0 = rad0 * np.sin(angle0)
        dist = np.sqrt((dx / max(r_max, 1e-6) - cx0) ** 2 + (dy / max(r_max, 1e-6) - cy0) ** 2)
        mask = (dist <= 0.22) & inside & (rng.random((h, w)) < 0.82)
        wafer[mask] = 2
    elif pattern == "Scratch":
        angle0 = float(rng.uniform(0.0, np.pi))
        offset = float(rng.uniform(-0.25, 0.25))
        line_dist = np.abs(
            (dx / max(r_max, 1e-6)) * np.sin(angle0)
            - (dy / max(r_max, 1e-6)) * np.cos(angle0)
            - offset
        )
        mask = (line_dist <= 0.045) & inside & (rng.random((h, w)) < 0.88)
        wafer[mask] = 2
    elif pattern == "Near-full":
        mask = inside & (rng.random((h, w)) < 0.88)
        wafer[mask] = 2
    elif pattern == "Random":
        mask = inside & (rng.random((h, w)) < 0.35)
        wafer[mask] = 2

    return wafer


def generate_synthetic_wm811k(
    n_lots: int = 80, wafers_per_lot: int = 12, seed: int = 2026
) -> pd.DataFrame:
    """Generate a synthetic WM-811K-schema DataFrame for CI and smoke testing.

    Args:
        n_lots: Number of wafer lots to synthesize.
        wafers_per_lot: Wafers per lot.
        seed: Deterministic RNG seed.

    Returns:
        DataFrame matching ``load_wm811k`` output columns.
    """
    rng = np.random.default_rng(seed)
    # Realistic imbalanced class mix including rare Scratch/Donut + zero-day classes
    lot_patterns = (
        ["none"] * int(n_lots * 0.45)
        + ["Edge-Ring"] * max(4, int(n_lots * 0.12))
        + ["Edge-Loc"] * max(4, int(n_lots * 0.10))
        + ["Center"] * max(4, int(n_lots * 0.09))
        + ["Loc"] * max(4, int(n_lots * 0.08))
        + ["Donut"] * max(3, int(n_lots * 0.05))
        + ["Scratch"] * max(3, int(n_lots * 0.05))
        + ["Near-full"] * max(2, int(n_lots * 0.03))
        + ["Random"] * max(2, int(n_lots * 0.03))
    )
    while len(lot_patterns) < n_lots:
        lot_patterns.append("none")
    lot_patterns = lot_patterns[:n_lots]
    rng.shuffle(lot_patterns)

    sizes = [(38, 38), (45, 48), (52, 52), (64, 64), (72, 70)]
    maps: list[npt.NDArray[np.uint8]] = []
    lot_ids: list[str] = []
    w_indices: list[int] = []
    die_sizes: list[float] = []
    f_types: list[str] = []

    for lot_idx, dom_pat in enumerate(lot_patterns):
        lot_id = f"LOT-{46000 + lot_idx:05d}"
        h, w = sizes[lot_idx % len(sizes)]
        die_sz = float([530.0, 840.0, 1180.0][lot_idx % 3])
        for w_i in range(1, wafers_per_lot + 1):
            if dom_pat == "none":
                pat = "none"
            elif dom_pat in ZERO_DAY_CLASSES:
                pat = dom_pat if rng.random() < 0.85 else "none"
            else:
                pat = dom_pat if rng.random() < 0.65 else "none"
            maps.append(_make_synthetic_wafer_map(pat, h, w, rng))
            lot_ids.append(lot_id)
            w_indices.append(w_i)
            die_sizes.append(die_sz)
            f_types.append(pat)

    return pd.DataFrame(
        {
            "wafer_map": maps,
            "lot_id": lot_ids,
            "wafer_index": np.asarray(w_indices, dtype=np.int32),
            "die_size": np.asarray(die_sizes, dtype=np.float32),
            "failure_type": f_types,
        }
    )


def generate_synthetic_secom(
    n_runs: int = 1567, n_cols: int = 591, seed: int = 2026
) -> pd.DataFrame:
    """Generate a SECOM-schema DataFrame with realistic NaNs and correlated sensor bands."""
    rng = np.random.default_rng(seed + 17)
    base = rng.normal(0.0, 1.0, size=(n_runs, n_cols)).astype(np.float32)
    # Add 4% missingness and a few constant columns like real UCI SECOM
    nan_mask = rng.random(base.shape) < 0.04
    base[nan_mask] = np.nan
    base[:, 5] = 1.0
    base[:, 13] = 0.0
    df = pd.DataFrame(base, columns=[f"s_{i}" for i in range(n_cols)])
    df["secom_fail"] = (rng.random(n_runs) < 0.066).astype(np.int8)
    return df
