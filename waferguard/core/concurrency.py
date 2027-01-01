"""Hybrid concurrency helpers: ProcessPoolExecutor over memmap spans (PRD Section 6.4)."""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

import numpy as np
import pandas as pd

from waferguard.features.polar import extract_polar_features


def _extract_span(memmap_path: Path, span: tuple[int, int]) -> pd.DataFrame:
    """Worker function: opens read-only ``np.memmap`` slice so big arrays are never pickled."""
    start, end = span
    mm = np.load(memmap_path, mmap_mode="r")
    chunk_arr = np.asarray(mm[start:end], dtype=np.uint8)
    df = extract_polar_features(chunk_arr)
    df.insert(0, "row", np.arange(start, end, dtype=np.int32))
    return df


def extract_polar_parallel(
    memmap_path: Path,
    n: int,
    chunk: int = 4096,
    max_workers: int | None = None,
) -> pd.DataFrame:
    """Extract polar features over ``wafer_maps.npy`` using ``ProcessPoolExecutor`` (Sec 6.4).

    Passes only ``(memmap_path, (start, end))`` to workers; each worker opens its own
    read-only memmap view. Automatically runs single-process for tiny datasets or when
    ``max_workers == 1``.

    Args:
        memmap_path: Path to ``wafer_maps.npy``.
        n: Total wafer rows to extract.
        chunk: Rows per worker chunk (default 4096).
        max_workers: Worker process count (defaults to ``os.cpu_count()``).

    Returns:
        DataFrame with ``row`` and all polar feature columns.
    """
    if n <= 0:
        return pd.DataFrame()
    spans = [(i, min(i + chunk, n)) for i in range(0, n, chunk)]
    workers = max_workers if max_workers is not None else min(len(spans), os.cpu_count() or 1)

    if workers <= 1 or len(spans) == 1:
        parts = [_extract_span(memmap_path, sp) for sp in spans]
        return pd.concat(parts, ignore_index=True)

    with ProcessPoolExecutor(max_workers=workers) as pool:
        parts = list(pool.map(_extract_span, repeat(memmap_path), spans))
    return pd.concat(parts, ignore_index=True)
