"""Week 1 (Day 1) pipeline: WM-811K memmap, SECOM fab context, telemetry, polar, and week1.md."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from waferguard.config import get_settings
from waferguard.core.concurrency import extract_polar_parallel
from waferguard.core.logging import get_logger
from waferguard.data.fab_context import build_fab_context
from waferguard.data.loaders import (
    ALL_CLASSES,
    generate_synthetic_secom,
    generate_synthetic_wm811k,
    load_secom,
    load_wm811k,
    save_table,
)
from waferguard.data.validation import (
    validate_routing_and_telemetry,
    validate_wafer_index_and_memmap,
)
from waferguard.data.wafer_maps import build_wafer_memmap
from waferguard.features.telemetry import compute_telemetry_features

logger = get_logger(__name__)


def _plot_eda_figures(
    memmap_path: Path,
    index_df: pd.DataFrame,
    polar_df: pd.DataFrame,
    true_skews: dict[str, int],
    est_skews: dict[str, float],
    figures_dir: Path,
) -> list[str]:
    """Generate the 3 Week 1 EDA figures (sample maps, radial/angular profiles, skew check)."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    # 1. Sample wafer maps per class
    mm = np.load(memmap_path, mmap_mode="r")
    classes = [c for c in ALL_CLASSES if (index_df["failure_type"].astype(str) == c).any()]
    n_cls = len(classes)
    ncols = 3
    nrows = max(1, (n_cls + ncols - 1) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(9.5, 3.1 * nrows))
    axes_flat = np.atleast_1d(axes).ravel()
    for ax in axes_flat:
        ax.axis("off")

    for idx_c, cls_name in enumerate(classes):
        sub = index_df.loc[index_df["failure_type"].astype(str) == cls_name]
        row_i = int(sub["row"].iloc[0])
        m3 = mm[row_i]
        # Render 0=white outside, 1=light blue pass, 2=crimson fail
        img = np.zeros((64, 64, 3), dtype=np.float32) + 0.96
        pass_m = m3[0] > 0
        fail_m = m3[1] > 0
        img[pass_m] = [0.76, 0.86, 0.96]
        img[fail_m] = [0.80, 0.14, 0.18]
        axes_flat[idx_c].imshow(img)
        axes_flat[idx_c].set_title(f"{cls_name} (n={len(sub)})", fontsize=9.5)
    fig.suptitle("WaferGuard — Example 64x64 Wafer Maps by Defect Class", fontsize=11)
    fig.tight_layout()
    p1 = figures_dir / "eda_sample_maps.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1.name)

    # 2. Radial & angular profiles separating Edge-Ring vs Donut vs Center vs Scratch
    merged_p = index_df[["row", "failure_type"]].merge(polar_df, on="row", how="inner")
    rad_cols = [f"rad_d{k}" for k in range(10)]
    fig, axes2 = plt.subplots(1, 2, figsize=(12.0, 4.4))
    for cls_name, color in (
        ("Center", "#1f77b4"),
        ("Donut", "#ff7f0e"),
        ("Edge-Ring", "#d62728"),
        ("Scratch", "#2ca02c"),
        ("none", "#7f7f7f"),
    ):
        sub = merged_p.loc[merged_p["failure_type"].astype(str) == cls_name]
        if not sub.empty:
            prof = sub[rad_cols].mean().to_numpy()
            axes2[0].plot(range(1, 11), prof, marker="o", label=cls_name, color=color)
    axes2[0].set_xlabel("Radial Ring Bin k (1=Center -> 10=Edge)")
    axes2[0].set_ylabel("Mean Failing-Die Density D(k)")
    axes2[0].set_title("Radial Profiles Separate Center, Donut & Edge-Ring")
    axes2[0].legend()
    axes2[0].grid(alpha=0.3)

    # Line-ness boxplot / bar across key classes
    ln_classes = [
        c
        for c in ("Scratch", "Edge-Loc", "Loc", "Edge-Ring", "Donut", "Center")
        if (merged_p["failure_type"].astype(str) == c).any()
    ]
    ln_means = [
        float(merged_p.loc[merged_p["failure_type"].astype(str) == c, "lineness"].mean())
        for c in ln_classes
    ]
    axes2[1].bar(ln_classes, ln_means, color="#1f3a5f")
    axes2[1].set_ylabel("Mean Covariance Line-ness Score")
    axes2[1].set_title("Line-ness Score Highlights Scratch Signatures")
    axes2[1].tick_params(axis="x", rotation=20)
    axes2[1].grid(axis="y", alpha=0.3)
    fig.tight_layout()
    p2 = figures_dir / "eda_polar_profiles.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2.name)

    # 3. Clock skew recovery plot (true vs estimated offsets)
    ch_names = sorted(est_skews.keys())
    if ch_names:
        true_v = [float(true_skews.get(c, 0)) for c in ch_names]
        est_v = [float(est_skews[c]) for c in ch_names]
        fig, ax = plt.subplots(figsize=(7.5, 4.4))
        ax.scatter(true_v, est_v, color="#1f3a5f", s=45, label="Chambers")
        ax.plot([-100, 100], [-100, 100], linestyle="--", color="#d62728", label="Ideal y=x")
        ax.set_xlabel("Injected Tool Clock Offset (s)")
        ax.set_ylabel("Cross-Correlation Estimated Offset (s)")
        ax.set_title("Per-Tool Clock-Skew Recovery (Section 5.6)")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        p3 = figures_dir / "eda_clock_skew.png"
        fig.savefig(p3, dpi=150)
        plt.close(fig)
        saved.append(p3.name)

    return saved


def run_week1_pipeline(
    processed_dir: Path | None = None,
    reports_dir: Path | None = None,
    eval_sets_dir: Path | None = None,
    seed: int = 2026,
    synthetic_lots: int = 0,
    wafers_per_lot: int = 12,
    sample_interval_s: int = 10,
    max_workers: int | None = None,
) -> dict[str, Any]:
    """Execute full Week 1 data alignment, memmap build, telemetry features, and polar extraction.

    Args:
        processed_dir: Override output directory (defaults to ``data/processed``).
        reports_dir: Override reports directory (defaults to ``reports``).
        eval_sets_dir: Override eval sets directory (defaults to ``eval_sets``).
        seed: Deterministic seed (PRD: 2026).
        synthetic_lots: If > 0, synthesize WM-811K + SECOM for smoke/CI run.
        wafers_per_lot: Wafers per synthetic lot.
        sample_interval_s: Telemetry sample step in seconds (default 10 s).
        max_workers: ProcessPoolExecutor worker count for polar features.

    Returns:
        Summary dictionary persisted to ``data/processed/pipeline_summary.json``.
    """
    started = time.perf_counter()
    settings = get_settings()
    proc_dir = processed_dir if processed_dir is not None else settings.processed_dir
    rep_dir = reports_dir if reports_dir is not None else settings.reports_dir
    ev_dir = eval_sets_dir if eval_sets_dir is not None else settings.eval_sets_dir
    proc_dir.mkdir(parents=True, exist_ok=True)
    rep_dir.mkdir(parents=True, exist_ok=True)

    wm_path = settings.raw_dir / "LSWMD.pkl"
    secom_path = settings.raw_dir / "secom.data"
    secom_labels = settings.raw_dir / "secom_labels.data"

    if synthetic_lots > 0:
        wm_df = generate_synthetic_wm811k(
            n_lots=synthetic_lots, wafers_per_lot=wafers_per_lot, seed=seed
        )
        secom_df = generate_synthetic_secom(seed=seed)
        secom_profile: dict[str, Any] = {
            "n_runs": len(secom_df),
            "n_features": 591,
            "overall_missing_pct": round(float(secom_df.isna().mean().mean() * 100.0), 2),
            "constant_columns": 2,
        }
        data_note = (
            f"Synthetic WM-811K + SECOM smoke run ({len(wm_df)} wafers, {synthetic_lots} lots). "
            "Place real `LSWMD.pkl`, `secom.data`, and `secom_labels.data` in `data/raw/` and "
            "re-run `python -m waferguard.features.pipeline`."
        )
        max_days: float | None = 14.0
    else:
        wm_df = load_wm811k(wm_path, labelled_only=True)
        secom_df, secom_profile = load_secom(secom_path, secom_labels)
        data_note = (
            f"Real WM-811K ({len(wm_df):,} labelled wafers) + UCI SECOM "
            f"({secom_profile['n_runs']:,} runs)."
        )
        max_days = 60.0

    # 1. Wafer maps memmap + lot-disjoint / zero-day split
    mm_res = build_wafer_memmap(wm_df, processed_dir=proc_dir, seed=seed)
    validate_wafer_index_and_memmap(mm_res.index_df, mm_res.memmap_path)

    # 2. Fab context builder (routes, chambers, SECOM telemetry, drift windows, PM logs, 60 cases)
    ctx = build_fab_context(
        index_df=mm_res.index_df,
        secom_df=secom_df,
        sensor_map_path=settings.configs_dir / "sensor_map.yaml",
        processed_dir=proc_dir,
        eval_sets_dir=ev_dir,
        seed=seed,
        sample_interval_s=sample_interval_s,
        max_telemetry_days=max_days,
    )
    validate_routing_and_telemetry(ctx.lots_df, ctx.routing_df, ctx.telemetry_df)

    # 3. Telemetry alignment: clock-skew estimation + merge_asof + drift + 48-D summary
    t_tel_start = time.perf_counter()
    tel_res = compute_telemetry_features(
        index_df=mm_res.index_df,
        lots_df=ctx.lots_df,
        routing_df=ctx.routing_df,
        telemetry_df=ctx.telemetry_df,
        pm_df=ctx.pm_df,
        processed_dir=proc_dir,
        tolerance_s=30,
    )
    tel_elapsed = round(time.perf_counter() - t_tel_start, 2)

    # 4. Polar feature extraction via ProcessPoolExecutor over memmap spans
    t_pol_start = time.perf_counter()
    polar_df = extract_polar_parallel(
        mm_res.memmap_path, n=mm_res.n_wafers, chunk=4096, max_workers=max_workers
    )
    polar_df.insert(0, "wafer_id", mm_res.index_df["wafer_id"].astype("string").to_numpy())
    save_table(polar_df, proc_dir / "polar_features.parquet")
    polar_elapsed = round(time.perf_counter() - t_pol_start, 2)

    # Compute skew estimation MAE vs injected offsets
    skew_errs = [
        abs(float(ctx.true_clock_offsets_s[ch]) - float(est))
        for ch, est in tel_res.estimated_skews_s.items()
        if ch in ctx.true_clock_offsets_s
    ]
    skew_mae_s = round(float(np.mean(skew_errs)), 2) if skew_errs else 0.0

    # 5. Generate EDA figures
    figs = _plot_eda_figures(
        mm_res.memmap_path,
        mm_res.index_df,
        polar_df,
        ctx.true_clock_offsets_s,
        tel_res.estimated_skews_s,
        rep_dir / "figures",
    )

    elapsed = round(time.perf_counter() - started, 2)
    split_counts = (
        mm_res.index_df.groupby(["split", "failure_type"], observed=True)
        .size()
        .unstack(fill_value=0)
    )

    summary: dict[str, Any] = {
        "n_wafers": mm_res.n_wafers,
        "n_lots": int(len(ctx.lots_df)),
        "n_route_steps": int(len(ctx.routing_df)),
        "n_telemetry_rows": int(len(ctx.telemetry_df)),
        "n_pm_logs": int(len(ctx.pm_df)),
        "n_investigations": len(ctx.investigations),
        "sensor_summary_dim": int(tel_res.wafer_sensor_summary_df.shape[1] - 2),
        "memory_before_mb": ctx.memory_before_mb,
        "memory_after_mb": ctx.memory_after_mb,
        "memory_reduction_pct": ctx.memory_reduction_pct,
        "merge_asof_matched": tel_res.merge_asof_matched,
        "merge_asof_dropped": tel_res.merge_asof_dropped,
        "clock_skew_mae_s": skew_mae_s,
        "telemetry_seconds": tel_elapsed,
        "polar_seconds": polar_elapsed,
        "elapsed_seconds": elapsed,
        "secom_profile": secom_profile,
        "figures": figs,
    }
    (proc_dir / "pipeline_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    _write_week1_report(
        rep_dir / "week1.md",
        summary=summary,
        split_counts=split_counts,
        true_skews=ctx.true_clock_offsets_s,
        est_skews=tel_res.estimated_skews_s,
        data_note=data_note,
    )
    logger.info(
        "Week 1 pipeline complete in %.2fs | wafers=%d | mem_reduction=%.2f%% | skew_MAE=%.2fs",
        elapsed,
        mm_res.n_wafers,
        ctx.memory_reduction_pct,
        skew_mae_s,
    )
    return summary


def _write_week1_report(
    report_path: Path,
    summary: dict[str, Any],
    split_counts: pd.DataFrame,
    true_skews: dict[str, int],
    est_skews: dict[str, float],
    data_note: str,
) -> None:
    """Write ``reports/week1.md`` covering data fixes, splits, memory, skew, and sensor map."""
    cols = [str(c) for c in split_counts.columns]
    sc_header = "| split | " + " | ".join(cols) + " |"
    sc_sep = "| :--- | " + " | ".join("---:" for _ in cols) + " |"
    sc_rows = [
        f"| {split_name} | "
        + " | ".join(str(int(split_counts.loc[split_name, c])) for c in split_counts.columns)
        + " |"
        for split_name in split_counts.index
    ]

    skew_rows = []
    for ch in sorted(est_skews.keys())[:10]:
        t_v = true_skews.get(ch, 0)
        e_v = est_skews[ch]
        skew_rows.append(f"| {ch} | {t_v:+d} s | {e_v:+.1f} s | {abs(t_v - e_v):.1f} s |")

    lines = [
        "# Samsung WaferGuard — Week 1 (Day 1) Gate-Check Report",
        "",
        f"> **Dataset note:** {data_note}",
        "",
        "## 1. Pipeline & Memory Gate Summary",
        "| Gate Criterion | PRD Target | Achieved |",
        "| :--- | :---: | :---: |",
        f"| Wafers / Lots processed | Lot-disjoint + zero-day | "
        f"{summary['n_wafers']:,} wafers / {summary['n_lots']:,} lots |",
        f"| DataFrame Memory Reduction | >= 60% | "
        f"{summary['memory_reduction_pct']:.2f}% "
        f"({summary['memory_before_mb']} -> {summary['memory_after_mb']} MB) |",
        f"| Telemetry Feature Runtime | < 180 s | {summary['telemetry_seconds']} s |",
        f"| Polar Extraction Runtime (ProcessPool) | < 120 s | {summary['polar_seconds']} s |",
        f"| Clock-Skew Estimation MAE | <= 10.0 s | {summary['clock_skew_mae_s']} s |",
        f"| `merge_asof` Alignment (tolerance=30s) | Logged, zero silent drops | "
        f"matched={summary['merge_asof_matched']}, outside_tol={summary['merge_asof_dropped']} |",
        f"| Fusion Sensor Summary Dim | 48-D per wafer | {summary['sensor_summary_dim']}-D |",
        "",
        "## 2. Class Counts per Lot-Disjoint Split (Zero-Day Held Out)",
        sc_header,
        sc_sep,
        *sc_rows,
        "",
        "## 3. Data Cleaning & Sensor-Map Rationale",
        "- **WM-811K:** Unwrapped nested `failureType` arrays, resized variable maps via "
        "nearest-neighbour to `64x64` preserving discrete `{0, 1, 2}` die states, packed into "
        "3-channel `uint8` memmap `[N, 3, 64, 64]` (pass, fail, radial mask `r_hat * 255`), "
        "and held out `Near-full` + `Random` exclusively in `zero_day`.",
        "- **UCI SECOM (`configs/sensor_map.yaml`):** Selected 15 well-populated non-constant "
        "process signals, standardized and scaled to physical fab setpoints (RF power, chamber "
        "pressure, showerhead temp, litho hotplate zones Z1-Z3, CMP downforce, robot vibration).",
        "- **Missingness:** Forward-filled only `<= 30 s` (`limit=3` ticks), preserving longer "
        "dropouts as `NaN` with explicit `*_missing` flags (never zero-filled).",
        "- **Detection != Cause:** Inline `INSP` and `TEST` steps sit at the end of the 14-step "
        "route and are excluded from upstream root-cause candidates.",
        "",
        "## 4. Sample Clock-Skew Recovery Table (Section 5.6)",
        "| Chamber | Injected Offset | Estimated Offset | Abs Error |",
        "| :--- | :---: | :---: | :---: |",
        *skew_rows,
        "",
        "## 5. Generated EDA Figures",
        "- `reports/figures/eda_sample_maps.png`",
        "- `reports/figures/eda_polar_profiles.png`",
        "- `reports/figures/eda_clock_skew.png`",
        "",
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    """CLI entrypoint for ``python -m waferguard.features.pipeline``."""
    parser = argparse.ArgumentParser(description="Run Samsung WaferGuard Week 1 Pipeline.")
    parser.add_argument("--seed", type=int, default=2026, help="Random seed (PRD: 2026)")
    parser.add_argument("--synthetic-lots", type=int, default=0, help="Run synthetic smoke lots")
    parser.add_argument("--wafers-per-lot", type=int, default=12, help="Synthetic wafers/lot")
    parser.add_argument("--interval", type=int, default=10, help="Telemetry sampling seconds")
    parser.add_argument("--workers", type=int, default=None, help="ProcessPool workers")
    parser.add_argument("--stage", type=str, default="all", help="Pipeline stage")
    args = parser.parse_args()

    run_week1_pipeline(
        seed=args.seed,
        synthetic_lots=args.synthetic_lots,
        wafers_per_lot=args.wafers_per_lot,
        sample_interval_s=args.interval,
        max_workers=args.workers,
    )


if __name__ == "__main__":
    main()
