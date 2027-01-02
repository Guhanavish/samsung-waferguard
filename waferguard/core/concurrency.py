"""Hybrid concurrency: ProcessPoolExecutor over memmap spans + asyncio.TaskGroup (Sec 6.4)."""

from __future__ import annotations

import asyncio
import os
from concurrent.futures import ProcessPoolExecutor
from datetime import timedelta
from itertools import repeat
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from waferguard.core.protocols import TelemetryStore
from waferguard.domain.descriptors import CohortStats, Suspect
from waferguard.features.polar import extract_polar_features


def _extract_span(memmap_path: Path, span: tuple[int, int]) -> pd.DataFrame:
    """Worker function: maps only its own read-only memmap span (never the full 2 GB file)."""
    start, end = span
    with memmap_path.open("rb") as fh:
        version = np.lib.format.read_magic(fh)
        shape, _fortran, _dtype = np.lib.format._read_array_header(fh, version)
        header_offset = fh.tell()
    row_bytes = int(np.prod(shape[1:]))
    chunk_arr = np.memmap(
        memmap_path,
        dtype=np.uint8,
        mode="r",
        offset=header_offset + start * row_bytes,
        shape=(end - start, *shape[1:]),
    )
    df = extract_polar_features(np.asarray(chunk_arr, dtype=np.uint8))
    df.insert(0, "row", np.arange(start, end, dtype=np.int32))
    return df


def extract_polar_parallel(
    memmap_path: Path,
    n: int,
    chunk: int = 4096,
    max_workers: int | None = None,
) -> pd.DataFrame:
    """Extract polar features over ``wafer_maps.npy`` using ``ProcessPoolExecutor`` (Sec 6.4)."""
    if n <= 0:
        return pd.DataFrame()
    spans = [(i, min(i + chunk, n)) for i in range(0, n, chunk)]
    # Cap default parallelism so 16 processes do not exceed RAM on 16 GB hosts
    # when each worker processes a 4096-wafer float32 chunk.
    workers = (
        max_workers
        if max_workers is not None
        else min(len(spans), os.cpu_count() or 1, 8)
    )

    if workers <= 1 or len(spans) == 1:
        parts = [_extract_span(memmap_path, sp) for sp in spans]
        return pd.concat(parts, ignore_index=True)

    with ProcessPoolExecutor(max_workers=workers) as pool:
        parts = list(pool.map(_extract_span, repeat(memmap_path), spans))
    return pd.concat(parts, ignore_index=True)


async def investigate_cohorts(
    store: TelemetryStore,
    suspects: list[Suspect],
    window_h: float = 4.0,
) -> list[CohortStats]:
    """Run concurrent chamber cohort lookups via ``asyncio.TaskGroup`` (PRD Section 6.4)."""
    if not suspects:
        return []
    win = timedelta(hours=window_h)
    tg_cls: Any = getattr(asyncio, "TaskGroup", None)
    if tg_cls is not None:
        tasks: list[asyncio.Task[CohortStats]] = []
        async with tg_cls() as tg:
            for s in suspects:
                tasks.append(tg.create_task(store.cohort(s.chamber_id, s.ts, win)))
        return [t.result() for t in tasks]

    results = await asyncio.gather(*[store.cohort(s.chamber_id, s.ts, win) for s in suspects])
    return list(results)
