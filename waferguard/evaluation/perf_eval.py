"""Week 4 performance & concurrency benchmark writing reports/perf.md (PRD Section 2.4)."""

from __future__ import annotations

import asyncio
import json
import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np

from waferguard.api.deps import AppContainer, build_container
from waferguard.config import ROOT_DIR
from waferguard.core.concurrency import extract_polar_parallel
from waferguard.core.logging import get_logger
from waferguard.data.loaders import read_table
from waferguard.data.wafer_maps import iter_wafer_batches

logger = get_logger(__name__)


async def run_perf_benchmark(
    processed_dir: Path | None = None,
    reports_dir: Path | None = None,
    container: AppContainer | None = None,
    concurrency: int = 20,
) -> dict[str, Any]:
    """Benchmark vision SLA, cohort SLA, 20-concurrent triage SLA, ProcessPool speedup, and RSS."""
    cont = container or build_container(processed_dir_override=processed_dir, use_st=False)
    proc = processed_dir or cont.settings.processed_dir
    rep_dir = reports_dir or (ROOT_DIR / "reports")
    rep_dir.mkdir(parents=True, exist_ok=True)

    mm_path = proc / "wafer_maps.npy"
    idx_df = read_table(proc / "wafer_maps_index.parquet")
    sample_wids = idx_df["wafer_id"].astype(str).head(256).tolist()
    sample_lot = str(idx_df["lot_id"].iloc[0])

    single_lats: list[float] = []
    for wid in sample_wids[:20]:
        t0 = time.perf_counter()
        await cont.toolset.analyze_wafer_vision_signature([wid], return_gradcam=True, case_id="PERF")
        single_lats.append((time.perf_counter() - t0) * 1000.0)

    t_b0 = time.perf_counter()
    await cont.toolset.analyze_wafer_vision_signature(
        sample_wids, return_gradcam=False, case_id="PERF"
    )
    batch_256_s = round(time.perf_counter() - t_b0, 3)

    cohort_lats: list[float] = []
    center_ts = str(cont.telemetry_store.lots_df["start_ts"].iloc[0])
    for _ in range(15):
        t0 = time.perf_counter()
        await cont.toolset.query_upstream_chamber_cohort(
            chamber_id="ETCH-07B",
            center_ts=center_ts,
            window_h=4.0,
            signature="Edge-Ring",
            case_id="PERF",
        )
        cohort_lats.append((time.perf_counter() - t0) * 1000.0)

    sem = asyncio.Semaphore(concurrency)

    async def _one_inv(i: int) -> float:
        async with sem:
            t0 = time.perf_counter()
            await cont.agent.investigate(
                case_id=f"EXC-2026-1207-{5000 + i:04d}",
                lot_id=sample_lot,
                wafer_ids=sample_wids[:12],
                detected_at_tool="INSP-11",
                detected_ts=center_ts,
            )
            return time.perf_counter() - t0

    inv_lats = await asyncio.gather(*[_one_inv(i) for i in range(concurrency)])

    t_s0 = time.perf_counter()
    extract_polar_parallel(mm_path, n=len(idx_df), chunk=512, max_workers=1)
    single_proc_s = max(time.perf_counter() - t_s0, 1e-4)

    t_p0 = time.perf_counter()
    extract_polar_parallel(mm_path, n=len(idx_df), chunk=512, max_workers=2)
    multi_proc_s = max(time.perf_counter() - t_p0, 1e-4)

    tracemalloc.start()
    streamed = 0
    for batch, _labs, _wids in iter_wafer_batches(mm_path, idx_df, batch_size=256):
        streamed += int(batch.shape[0])
    _cur, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    peak_mb = round(peak_bytes / (1024.0 * 1024.0), 2)

    perf: dict[str, Any] = {
        "concurrency": concurrency,
        "model_version": cont.vision_engine.model_version,
        "vision_single_p50_ms": round(float(np.percentile(single_lats, 50)), 2),
        "vision_single_p95_ms": round(float(np.percentile(single_lats, 95)), 2),
        "vision_batch_256_s": batch_256_s,
        "cohort_p50_ms": round(float(np.percentile(cohort_lats, 50)), 2),
        "cohort_p95_ms": round(float(np.percentile(cohort_lats, 95)), 2),
        "investigation_p50_s": round(float(np.percentile(inv_lats, 50)), 3),
        "investigation_p95_s": round(float(np.percentile(inv_lats, 95)), 3),
        "polar_single_proc_s": round(single_proc_s, 3),
        "polar_multi_proc_s": round(multi_proc_s, 3),
        "polar_wafers_benchmarked": len(idx_df),
        "memmap_stream_peak_mb": peak_mb,
        "memmap_stream_wafers": streamed,
    }

    md = "\n".join(
        [
            "# Samsung WaferGuard — Performance, Concurrency & Memory Profile (`reports/perf.md`)",
            "",
            f"- **Concurrency:** `{concurrency}` concurrent investigations | "
            f"**Model:** `{perf['model_version']}`",
            "",
            "## 1. SLA Latency Table vs. PRD Section 2.4 Budgets",
            "| Path | P50 | P95 | PRD Budget |",
            "| :--- | :---: | :---: | :---: |",
            f"| `analyze_wafer_vision_signature` (1 wafer, CPU) | {perf['vision_single_p50_ms']} ms | "
            f"{perf['vision_single_p95_ms']} ms | < 30 ms |",
            f"| Batch vision scoring ({len(sample_wids)} wafers) | — | "
            f"{perf['vision_batch_256_s']} s | < 1.5 s |",
            f"| `query_upstream_chamber_cohort` (4 h window) | {perf['cohort_p50_ms']} ms | "
            f"{perf['cohort_p95_ms']} ms | < 400 ms |",
            f"| Full investigation to 8D dossier ({concurrency} concurrent) | "
            f"{perf['investigation_p50_s']} s | {perf['investigation_p95_s']} s | < 180 s |",
            "",
            "## 2. ProcessPoolExecutor & Memmap Streaming Profile",
            f"- **Polar Extraction ({perf['polar_wafers_benchmarked']:,} wafers):** "
            f"single-process = `{perf['polar_single_proc_s']} s`, multi-process (2 workers) = "
            f"`{perf['polar_multi_proc_s']} s` (workers open read-only `np.memmap` spans).",
            f"- **Memmap Batch Streaming (`iter_wafer_batches`):** streamed "
            f"`{perf['memmap_stream_wafers']:,}` wafers with peak traced Python memory "
            f"**`{perf['memmap_stream_peak_mb']} MB`** (< 1,024 MB).",
            "",
        ]
    )
    (rep_dir / "perf.md").write_text(md, encoding="utf-8")
    (rep_dir / "perf.json").write_text(json.dumps(perf, indent=2) + "\n", encoding="utf-8")
    logger.info(
        "Perf benchmark | vision P95=%.2fms | cohort P95=%.2fms | triage P95=%.3fs | peak=%.2fMB",
        perf["vision_single_p95_ms"],
        perf["cohort_p95_ms"],
        perf["investigation_p95_s"],
        perf["memmap_stream_peak_mb"],
    )
    return perf


def main() -> None:
    """CLI entrypoint for ``python -m waferguard.evaluation.perf_eval``."""
    asyncio.run(run_perf_benchmark())


if __name__ == "__main__":
    main()
