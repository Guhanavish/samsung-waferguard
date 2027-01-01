"""Wafer map 64x64x3 uint8 memmap builder, lot-disjoint splits, and streaming generator."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd

from waferguard.core.logging import get_logger
from waferguard.data.loaders import ZERO_DAY_CLASSES, save_table

logger = get_logger(__name__)

TARGET_SIZE = 64


def resize_nearest_uint8(
    wafer_map: npt.NDArray[np.uint8], target_size: int = TARGET_SIZE
) -> npt.NDArray[np.uint8]:
    """Vectorised nearest-neighbour resize preserving discrete die states ``{0, 1, 2}``.

    Args:
        wafer_map: 2D array with values 0 (outside), 1 (pass), 2 (fail).
        target_size: Output height and width (PRD: 64).

    Returns:
        Resized uint8 array of shape ``(target_size, target_size)``.
    """
    arr = np.asarray(wafer_map, dtype=np.uint8)
    h, w = arr.shape
    if h == target_size and w == target_size:
        return arr
    row_idx = np.clip(np.floor(np.linspace(0, h - 1e-6, target_size)).astype(np.int64), 0, h - 1)
    col_idx = np.clip(np.floor(np.linspace(0, w - 1e-6, target_size)).astype(np.int64), 0, w - 1)
    resized: npt.NDArray[np.uint8] = arr[np.ix_(row_idx, col_idx)]
    return resized


def _precompute_radial_grid(size: int = TARGET_SIZE) -> npt.NDArray[np.uint8]:
    """Pre-compute ``r_hat * 255`` lookup grid on a ``size x size`` wafer canvas."""
    yy, xx = np.mgrid[0:size, 0:size]
    c = (size - 1) / 2.0
    r = np.sqrt((xx - c) ** 2 + (c - yy) ** 2)
    r_hat = np.clip(r / max(c, 1e-6), 0.0, 1.0)
    return np.asarray(np.rint(r_hat * 255.0), dtype=np.uint8)


_RADIAL_GRID_64 = _precompute_radial_grid(TARGET_SIZE)


def wafer_to_3ch(
    wafer_map: npt.NDArray[np.uint8], target_size: int = TARGET_SIZE
) -> npt.NDArray[np.uint8]:
    """Convert raw 2D wafer map to ``[3, 64, 64]`` uint8 tensor (PRD Section 4.2).

    Channels:
        - Ch 0: pass dies (1 where state == 1 else 0)
        - Ch 1: fail dies (1 where state == 2 else 0)
        - Ch 2: radial mask (``round(r_hat * 255)`` inside wafer where state > 0, else 0)

    Args:
        wafer_map: Raw 2D wafer array.
        target_size: Spatial resolution (default 64).

    Returns:
        Uint8 array of shape ``(3, target_size, target_size)``.
    """
    grid = resize_nearest_uint8(wafer_map, target_size=target_size)
    rad_grid = (
        _RADIAL_GRID_64 if target_size == TARGET_SIZE else _precompute_radial_grid(target_size)
    )
    out = np.zeros((3, target_size, target_size), dtype=np.uint8)
    out[0] = (grid == 1).astype(np.uint8)
    out[1] = (grid == 2).astype(np.uint8)
    out[2] = np.where(grid > 0, rad_grid, 0).astype(np.uint8)
    return out


def assign_lot_disjoint_splits(
    lot_ids: pd.Series,
    failure_types: pd.Series,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    seed: int = 2026,
) -> pd.Series:
    """Assign ``train``/``val``/``test``/``zero_day`` strictly by ``lot_id`` (Section 4.3).

    Any lot containing ``Near-full`` or ``Random`` wafers is routed to ``zero_day``
    (or individual ``Near-full``/``Random`` maps are isolated into ``zero_day`` so they
    never enter ``train``, ``val``, or ``test``). Known-class lots are partitioned
    70 / 15 / 15 by unique ``lot_id`` so zero lots span train and test.

    Args:
        lot_ids: Series of lot identifiers.
        failure_types: Series of defect class names.
        train_frac: Fraction of known lots assigned to ``train`` (default 0.70).
        val_frac: Fraction of known lots assigned to ``val`` (default 0.15).
        seed: Deterministic seed.

    Returns:
        Categorical Series with values in ``{"train", "val", "test", "zero_day"}``.
    """
    rng = np.random.default_rng(seed)
    lot_arr = lot_ids.astype(str).to_numpy()
    ft_arr = failure_types.astype(str).to_numpy()
    is_zd = np.isin(ft_arr, ZERO_DAY_CLASSES)

    # Identify lots that have any non-zero-day wafers for train/val/test assignment
    unique_lots = np.unique(lot_arr[~is_zd])
    perm = rng.permutation(unique_lots)
    n_lots = len(perm)
    n_train = max(1, int(round(n_lots * train_frac)))
    n_val = max(1, int(round(n_lots * val_frac)))
    if n_train + n_val >= n_lots and n_lots >= 3:
        n_train = n_lots - 2
        n_val = 1

    lot_split: dict[str, str] = {}
    for lot in perm[:n_train]:
        lot_split[str(lot)] = "train"
    for lot in perm[n_train : n_train + n_val]:
        lot_split[str(lot)] = "val"
    for lot in perm[n_train + n_val :]:
        lot_split[str(lot)] = "test"

    splits = [
        "zero_day" if zd else lot_split.get(str(lot), "test")
        for lot, zd in zip(lot_arr, is_zd, strict=True)
    ]
    return pd.Series(splits, index=lot_ids.index, dtype="category")


@dataclass(frozen=True)
class WaferMemmapBuildResult:
    """Artifacts written by ``build_wafer_memmap``."""

    memmap_path: Path
    index_path: Path
    npz_path: Path | None
    n_wafers: int
    index_df: pd.DataFrame


def build_wafer_memmap(
    wm_df: pd.DataFrame,
    processed_dir: Path,
    seed: int = 2026,
    export_npz_max_rows: int = 5000,
) -> WaferMemmapBuildResult:
    """Build ``wafer_maps.npy`` memmap ``[N,3,64,64]`` uint8 and ``wafer_maps_index.parquet``.

    Args:
        wm_df: Cleaned WM-811K DataFrame from ``load_wm811k`` or ``generate_synthetic_wm811k``.
        processed_dir: Output directory (``data/processed``).
        seed: Seed for lot-disjoint splitting.
        export_npz_max_rows: Also export compressed ``wafer_maps.npz`` if ``N <= max``.

    Returns:
        ``WaferMemmapBuildResult`` with paths and index DataFrame.
    """
    processed_dir.mkdir(parents=True, exist_ok=True)
    n_wafers = len(wm_df)
    memmap_path = processed_dir / "wafer_maps.npy"
    mm = np.lib.format.open_memmap(  # type: ignore[no-untyped-call]
        memmap_path, mode="w+", dtype=np.uint8, shape=(n_wafers, 3, TARGET_SIZE, TARGET_SIZE)
    )

    die_counts = np.empty(n_wafers, dtype=np.int32)
    fail_ratios = np.empty(n_wafers, dtype=np.float32)
    orig_h = np.empty(n_wafers, dtype=np.int16)
    orig_w = np.empty(n_wafers, dtype=np.int16)

    raw_maps = wm_df["wafer_map"].tolist()
    for i, raw_map in enumerate(raw_maps):
        arr = np.asarray(raw_map, dtype=np.uint8)
        h, w = arr.shape
        orig_h[i] = h
        orig_w[i] = w
        n_dies = int(np.count_nonzero(arr > 0))
        n_fail = int(np.count_nonzero(arr == 2))
        die_counts[i] = n_dies
        fail_ratios[i] = float(n_fail / max(n_dies, 1))
        mm[i] = wafer_to_3ch(arr, TARGET_SIZE)
    mm.flush()

    lot_ids = wm_df["lot_id"].astype(str)
    w_idx = wm_df["wafer_index"].astype(np.int32)
    wafer_ids = [f"{lot}-W{int(wi):02d}" for lot, wi in zip(lot_ids, w_idx, strict=True)]
    # Ensure wafer_id uniqueness even if duplicate waferIndex exists in raw data
    seen: dict[str, int] = {}
    unique_wids: list[str] = []
    for wid in wafer_ids:
        if wid in seen:
            seen[wid] += 1
            unique_wids.append(f"{wid}_{seen[wid]}")
        else:
            seen[wid] = 0
            unique_wids.append(wid)

    splits = assign_lot_disjoint_splits(lot_ids, wm_df["failure_type"], seed=seed)
    index_df = pd.DataFrame(
        {
            "wafer_id": pd.Series(unique_wids, dtype="string"),
            "lot_id": lot_ids.astype("category"),
            "row": np.arange(n_wafers, dtype=np.int32),
            "failure_type": wm_df["failure_type"].astype("category"),
            "split": splits,
            "die_count": die_counts,
            "fail_ratio": fail_ratios,
            "orig_h": orig_h,
            "orig_w": orig_w,
            "die_size": wm_df["die_size"].astype(np.float32).to_numpy(),
        }
    )

    index_path = save_table(index_df, processed_dir / "wafer_maps_index.parquet")

    npz_path: Path | None = None
    if n_wafers <= export_npz_max_rows:
        npz_path = processed_dir / "wafer_maps.npz"
        np.savez_compressed(
            npz_path,
            X=np.asarray(mm),
            y=index_df["failure_type"].astype(str).to_numpy(),
            wafer_id=index_df["wafer_id"].astype(str).to_numpy(),
        )

    del mm
    logger.info(
        "Built wafer memmap %s: shape=(%d, 3, %d, %d)",
        memmap_path,
        n_wafers,
        TARGET_SIZE,
        TARGET_SIZE,
    )
    return WaferMemmapBuildResult(
        memmap_path=memmap_path,
        index_path=index_path,
        npz_path=npz_path,
        n_wafers=n_wafers,
        index_df=index_df,
    )


def iter_wafer_batches(
    memmap_path: Path,
    index_df: pd.DataFrame,
    batch_size: int = 256,
) -> Iterator[tuple[npt.NDArray[np.float32], npt.NDArray[np.str_], npt.NDArray[np.str_]]]:
    """Memory-flat generator streaming float32 batches from ``wafer_maps.npy`` (Section 6.6).

    Yields:
        Tuples of ``(batch_float32 [B,3,64,64], labels [B], wafer_ids [B])``.
    """
    mm = np.load(memmap_path, mmap_mode="r")
    rows = index_df["row"].to_numpy(dtype=np.int64)
    labels = index_df["failure_type"].astype(str).to_numpy()
    wids = index_df["wafer_id"].astype(str).to_numpy()

    for start in range(0, len(rows), batch_size):
        end = min(start + batch_size, len(rows))
        sl = rows[start:end]
        batch = np.asarray(mm[sl], dtype=np.float32)
        batch[:, 2, :, :] /= 255.0
        yield batch, labels[start:end], wids[start:end]
