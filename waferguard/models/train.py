"""Week 2 training orchestrator: baseline + 12 WaferNetHybrid runs, novelty, Grad-CAM, reports."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from waferguard.config import get_settings
from waferguard.core.logging import get_logger
from waferguard.data.loaders import KNOWN_CLASSES, read_table
from waferguard.evaluation.novelty_eval import export_thresholds_yaml
from waferguard.evaluation.vision_eval import (
    plot_confusion_matrix,
    plot_gradcam_grid,
    plot_novelty_histograms_and_roc,
    plot_per_class_pr_curves,
    plot_reconstruction_examples,
)
from waferguard.models.baselines import run_polar_gbdt_baseline
from waferguard.models.dataset import (
    CLASS_TO_IDX,
    MemmapWaferDataset,
    SensorStandardizer,
    build_class_balanced_sampler,
)
from waferguard.models.gradcam import evaluate_gradcam_localization
from waferguard.models.losses import compute_inv_sqrt_alpha
from waferguard.models.network import WaferNetHybrid
from waferguard.models.novelty import NoveltyDetector
from waferguard.models.registry import ModelRegistry
from waferguard.models.trainer import (
    TrainConfig,
    evaluate_loader,
    summarize_classification,
    train_wafernet,
)

logger = get_logger(__name__)


def build_experiment_grid(
    epochs: int = 25, batch_size: int = 256, seed: int = 2026
) -> list[TrainConfig]:
    """Return 12 WaferNetHybrid experiments covering gamma, attention, aug, sampler & lambda_r."""
    base_kw: dict[str, Any] = {"epochs": epochs, "batch_size": batch_size, "seed": seed}
    return [
        TrainConfig(run_name="wafernet_gamma0", focal_gamma=0.0, **base_kw),
        TrainConfig(run_name="wafernet_gamma1", focal_gamma=1.0, **base_kw),
        TrainConfig(run_name="wafernet_gamma2_full", focal_gamma=2.0, **base_kw),
        TrainConfig(run_name="wafernet_gamma3", focal_gamma=3.0, **base_kw),
        TrainConfig(
            run_name="wafernet_no_attention", focal_gamma=2.0, use_attention=False, **base_kw
        ),
        TrainConfig(run_name="wafernet_no_aug", focal_gamma=2.0, use_aug=False, **base_kw),
        TrainConfig(
            run_name="wafernet_no_sampler",
            focal_gamma=2.0,
            use_balanced_sampler=False,
            **base_kw,
        ),
        TrainConfig(run_name="wafernet_lr_0p1", focal_gamma=2.0, lambda_recon=0.1, **base_kw),
        TrainConfig(run_name="wafernet_lr_0p25", focal_gamma=2.0, lambda_recon=0.25, **base_kw),
        TrainConfig(run_name="wafernet_lr_1p0", focal_gamma=2.0, lambda_recon=1.0, **base_kw),
        TrainConfig(run_name="wafernet_lr_2p0", focal_gamma=2.0, lambda_recon=2.0, **base_kw),
        TrainConfig(
            run_name="wafernet_no_sensor_fusion",
            focal_gamma=2.0,
            use_sensor_fusion=False,
            **base_kw,
        ),
    ]


def _collect_sample_tensors(
    dataset: MemmapWaferDataset, max_n: int = 256
) -> tuple[torch.Tensor, torch.Tensor, np.ndarray[Any, np.dtype[np.int64]]]:
    """Read up to ``max_n`` samples from a split dataset for Grad-CAM and reconstruction plots."""
    n = min(len(dataset), max_n)
    imgs: list[torch.Tensor] = []
    sens: list[torch.Tensor] = []
    labs: list[int] = []
    for i in range(n):
        im, se, cl, _sv, _wid = dataset[i]
        imgs.append(im)
        sens.append(se)
        labs.append(int(cl.item()))
    if not imgs:
        return (
            torch.zeros((0, 3, 64, 64), dtype=torch.float32),
            torch.zeros((0, 48), dtype=torch.float32),
            np.zeros(0, dtype=np.int64),
        )
    return torch.stack(imgs), torch.stack(sens), np.asarray(labs, dtype=np.int64)


def run_week2_training(
    processed_dir: Path | None = None,
    artifacts_dir: Path | None = None,
    reports_dir: Path | None = None,
    epochs: int = 25,
    batch_size: int = 256,
    seed: int = 2026,
    quick_smoke: bool = False,
    device: str | None = None,
) -> dict[str, Any]:
    """Run full Week 2 baseline + 12-run WaferNetHybrid sweep, novelty, Grad-CAM, promotion."""
    started = time.perf_counter()
    settings = get_settings()
    proc_dir = processed_dir if processed_dir is not None else settings.processed_dir
    art_dir = artifacts_dir if artifacts_dir is not None else settings.artifacts_dir
    rep_dir = reports_dir if reports_dir is not None else settings.reports_dir
    rep_dir.mkdir(parents=True, exist_ok=True)

    dev = device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    memmap_path = proc_dir / "wafer_maps.npy"
    index_df = read_table(proc_dir / "wafer_maps_index.parquet")
    polar_df = read_table(proc_dir / "polar_features.parquet")
    sensor_df = read_table(proc_dir / "wafer_sensor_summary.parquet")

    sensor_aligned = index_df[["wafer_id", "lot_id", "split"]].merge(
        sensor_df, on=["wafer_id", "lot_id"], how="left"
    )
    train_mask = sensor_aligned["split"].astype(str) == "train"
    val_mask = sensor_aligned["split"].astype(str) == "val"
    test_mask = sensor_aligned["split"].astype(str) == "test"
    zd_mask = sensor_aligned["split"].astype(str) == "zero_day"

    standardizer = SensorStandardizer().fit(
        sensor_aligned.loc[train_mask].drop(columns=["split"])
    )
    all_sensors = standardizer.transform(sensor_aligned.drop(columns=["split"]), target_dim=48)

    tr_idx = index_df.loc[train_mask].reset_index(drop=True)
    va_idx = index_df.loc[val_mask].reset_index(drop=True)
    te_idx = index_df.loc[test_mask].reset_index(drop=True)
    zd_idx = index_df.loc[zd_mask].reset_index(drop=True)

    tr_sen = all_sensors[train_mask.to_numpy()]
    va_sen = all_sensors[val_mask.to_numpy()]
    te_sen = all_sensors[test_mask.to_numpy()]
    zd_sen = all_sensors[zd_mask.to_numpy()]

    tr_labels = np.asarray(
        [CLASS_TO_IDX[str(c)] for c in tr_idx["failure_type"].astype(str)], dtype=np.int64
    )
    alpha = compute_inv_sqrt_alpha(np.bincount(tr_labels, minlength=len(KNOWN_CLASSES)))

    baseline_res = run_polar_gbdt_baseline(index_df, polar_df, seed=seed)
    exp_rows: list[dict[str, Any]] = [baseline_res]

    va_ds = MemmapWaferDataset(memmap_path, va_idx, va_sen, augment=False, seed=seed)
    te_ds = MemmapWaferDataset(memmap_path, te_idx, te_sen, augment=False, seed=seed)
    zd_ds = MemmapWaferDataset(memmap_path, zd_idx, zd_sen, augment=False, seed=seed)

    va_loader: DataLoader[Any] = DataLoader(va_ds, batch_size=batch_size, shuffle=False)
    te_loader: DataLoader[Any] = DataLoader(te_ds, batch_size=batch_size, shuffle=False)
    zd_loader: DataLoader[Any] | None = (
        DataLoader(zd_ds, batch_size=batch_size, shuffle=False) if len(zd_ds) > 0 else None
    )

    grid = build_experiment_grid(
        epochs=1 if quick_smoke else epochs,
        batch_size=min(batch_size, 64) if quick_smoke else batch_size,
        seed=seed,
    )
    if quick_smoke:
        grid = [grid[0], grid[2]]

    best_model: WaferNetHybrid | None = None
    best_cfg: TrainConfig | None = None
    best_val_f1 = -1.0
    best_val_cwr = -1.0
    best_test_preds = None
    best_zd_preds = None
    best_novelty: NoveltyDetector | None = None
    best_zd_eval: dict[str, Any] | None = None
    best_row: dict[str, Any] = {}

    for cfg in grid:
        tr_ds = MemmapWaferDataset(memmap_path, tr_idx, tr_sen, augment=cfg.use_aug, seed=cfg.seed)
        if cfg.use_balanced_sampler:
            sampler = build_class_balanced_sampler(tr_labels, power=0.5)
            tr_loader: DataLoader[Any] = DataLoader(
                tr_ds, batch_size=cfg.batch_size, sampler=sampler
            )
        else:
            tr_loader = DataLoader(tr_ds, batch_size=cfg.batch_size, shuffle=True)

        model = WaferNetHybrid(
            in_channels=3,
            num_classes=len(KNOWN_CLASSES),
            sensor_dim=48,
            use_attention=cfg.use_attention,
            use_sensor_fusion=cfg.use_sensor_fusion,
        )
        run_res = train_wafernet(model, tr_loader, va_loader, alpha=alpha, cfg=cfg, device=dev)

        val_preds = evaluate_loader(model, va_loader, device=dev)
        test_preds = evaluate_loader(model, te_loader, device=dev)
        test_m = summarize_classification(test_preds)

        novelty = NoveltyDetector(shrinkage=1e-3, fdr_q=0.05).fit(val_preds.recon_mse, val_preds.z)
        none_idx = CLASS_TO_IDX["none"]
        if zd_loader is not None:
            zd_preds = evaluate_loader(model, zd_loader, device=dev)
            zd_eval = novelty.evaluate_zero_day(
                known_mse=test_preds.recon_mse,
                known_z=test_preds.z,
                zd_mse=zd_preds.recon_mse,
                zd_z=zd_preds.z,
                known_none_mask=(test_preds.y_true == none_idx),
            )
            zd_auroc = float(zd_eval["auroc_combined"])
        else:
            zd_preds = None
            zd_eval = {
                "auroc_mse": 0.5,
                "auroc_mahalanobis": 0.5,
                "auroc_combined": 0.5,
                "far_on_none": 0.0,
                "zero_day_recall": 0.0,
                "methods": {},
            }
            zd_auroc = 0.5

        row = {
            "run_name": cfg.run_name,
            "backend": "pytorch",
            "setting": (
                f"g={cfg.focal_gamma} lr={cfg.lambda_recon} attn={int(cfg.use_attention)} "
                f"aug={int(cfg.use_aug)} bal={int(cfg.use_balanced_sampler)} "
                f"sen={int(cfg.use_sensor_fusion)}"
            ),
            "val_macro_f1": run_res.best_val_macro_f1,
            "val_cwr": run_res.best_val_cwr,
            "test_macro_f1": test_m["macro_f1"],
            "test_cwr": test_m["cwr"],
            "scratch_recall": test_m["scratch_recall"],
            "donut_recall": test_m["donut_recall"],
            "false_alarm_rate": test_m["false_alarm_rate"],
            "severity_mae": test_m["severity_mae"],
            "zero_day_auroc": zd_auroc,
            "best_epoch": run_res.best_epoch,
        }
        exp_rows.append(row)
        logger.info(
            "Run %-25s | val_F1=%.4f | test_F1=%.4f | CWR=%.4f | AUROC=%.4f",
            cfg.run_name,
            row["val_macro_f1"],
            row["test_macro_f1"],
            row["test_cwr"],
            row["zero_day_auroc"],
        )

        is_better = (run_res.best_val_macro_f1 > best_val_f1 + 1e-4) or (
            abs(run_res.best_val_macro_f1 - best_val_f1) <= 1e-4
            and run_res.best_val_cwr > best_val_cwr
        )
        if is_better:
            best_val_f1 = run_res.best_val_macro_f1
            best_val_cwr = run_res.best_val_cwr
            best_model = model
            best_cfg = cfg
            best_test_preds = test_preds
            best_zd_preds = zd_preds
            best_novelty = novelty
            best_zd_eval = zd_eval
            best_row = row

    assert (
        best_model is not None
        and best_cfg is not None
        and best_test_preds is not None
        and best_novelty is not None
        and best_zd_eval is not None
    )

    sample_imgs, sample_sens, sample_labs = _collect_sample_tensors(te_ds, max_n=256)
    zd_sample_imgs, zd_sample_sens, _zd_labs = _collect_sample_tensors(zd_ds, max_n=12)
    gcam_metrics = evaluate_gradcam_localization(
        best_model,
        sample_imgs,
        sample_sens,
        sample_labs,
        none_class_idx=CLASS_TO_IDX["none"],
        max_samples=100,
        device=dev,
    )

    fig_dir = rep_dir / "figures"
    plot_confusion_matrix(
        best_test_preds.y_true, best_test_preds.y_pred, fig_dir / "confusion_matrix.png"
    )
    plot_per_class_pr_curves(
        best_test_preds.y_true, best_test_preds.probs, fig_dir / "per_class_pr_curves.png"
    )
    te_comb = best_novelty.combined_score(
        best_test_preds.recon_mse, best_novelty.mahalanobis_sq(best_test_preds.z)
    )
    zd_mse_arr = (
        best_zd_preds.recon_mse if best_zd_preds is not None else np.zeros(0, dtype=np.float64)
    )
    zd_comb_arr = (
        best_novelty.combined_score(
            best_zd_preds.recon_mse, best_novelty.mahalanobis_sq(best_zd_preds.z)
        )
        if best_zd_preds is not None
        else np.zeros(0, dtype=np.float64)
    )
    plot_novelty_histograms_and_roc(
        best_test_preds.recon_mse,
        zd_mse_arr,
        te_comb,
        zd_comb_arr,
        fig_dir / "novelty_mse_histograms.png",
        fig_dir / "novelty_roc_curve.png",
    )
    plot_gradcam_grid(
        best_model, sample_imgs, sample_sens, sample_labs, fig_dir / "gradcam_grid.png", device=dev
    )
    plot_reconstruction_examples(
        best_model,
        sample_imgs,
        sample_sens,
        zd_sample_imgs,
        zd_sample_sens,
        fig_dir / "reconstruction_examples.png",
        device=dev,
    )

    final_metrics: dict[str, Any] = {
        "selected_run": best_cfg.run_name,
        "macro_f1": best_row["test_macro_f1"],
        "cwr": best_row["test_cwr"],
        "scratch_recall": best_row["scratch_recall"],
        "donut_recall": best_row["donut_recall"],
        "zero_day_auroc": best_zd_eval["auroc_combined"],
        "auroc_mse": best_zd_eval["auroc_mse"],
        "auroc_mahalanobis": best_zd_eval["auroc_mahalanobis"],
        "false_alarm_rate": best_row["false_alarm_rate"],
        "novelty_far_on_none": best_zd_eval["far_on_none"],
        "severity_mae": best_row["severity_mae"],
        "gradcam_localization": gcam_metrics["localization_rate"],
        "gradcam_checked": int(gcam_metrics["n_checked"]),
        "baseline_macro_f1": baseline_res["test_macro_f1"],
        "elapsed_seconds": round(time.perf_counter() - started, 2),
    }

    registry = ModelRegistry(art_dir / "models")
    registry.save_version(
        version="v1",
        model=best_model,
        standardizer=standardizer,
        novelty=best_novelty,
        metrics=final_metrics,
        promote=True,
    )
    export_thresholds_yaml(best_novelty, best_zd_eval, art_dir / "thresholds" / "thresholds.yaml")

    exp_df = pd.DataFrame(exp_rows)
    exp_df.to_csv(rep_dir / "week2_experiments.csv", index=False)
    _write_week2_report(rep_dir / "week2.md", final_metrics, exp_df, best_zd_eval)
    logger.info(
        "Week 2 complete in %.2fs | promoted=v1 (%s) | F1=%.4f | AUROC=%.4f",
        final_metrics["elapsed_seconds"],
        best_cfg.run_name,
        final_metrics["macro_f1"],
        final_metrics["zero_day_auroc"],
    )
    return final_metrics


def _write_week2_report(
    report_path: Path,
    metrics: dict[str, Any],
    exp_df: pd.DataFrame,
    zd_eval: dict[str, Any],
) -> None:
    """Write ``reports/week2.md`` with scorecard, experiment matrix, and threshold comparison."""

    def _st(ok: bool) -> str:
        return "Pass" if ok else "Below target"

    exp_lines = [
        "| run_name | setting | val_F1 | test_F1 | CWR | Scratch | Donut | FAR | "
        "SevMAE | ZD_AUROC |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for rec in exp_df.to_dict(orient="records"):
        exp_lines.append(
            f"| {rec['run_name']} | {rec['setting']} | {rec['val_macro_f1']:.4f} | "
            f"{rec['test_macro_f1']:.4f} | {rec['test_cwr']:.4f} | "
            f"{rec['scratch_recall']:.3f} | {rec['donut_recall']:.3f} | "
            f"{rec['false_alarm_rate']:.4f} | {rec['severity_mae']:.2f} | "
            f"{rec['zero_day_auroc']:.4f} |"
        )

    thr_lines = [
        "| Threshold Method | Threshold | FAR on `none` | Zero-Day Recall |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for m_name, vals in zd_eval.get("methods", {}).items():
        thr_lines.append(
            f"| {m_name} | {vals['threshold']} | {vals['far_on_none']:.4f} | "
            f"{vals['zero_day_recall']:.4f} |"
        )

    lines = [
        "# Samsung WaferGuard — Week 2 (Day 2) WaferNet-Hybrid Report",
        "",
        f"- **Promoted Model:** `WaferNetHybrid` (`{metrics['selected_run']}`) -> "
        "`artifacts/models/v1/`",
        f"- **Baseline Polar+GBDT Test Macro-F1:** `{metrics['baseline_macro_f1']:.4f}`",
        "",
        "## 1. Test Metrics vs. PRD Section 2.2 Targets (Lot-Disjoint Split)",
        "| Metric | PRD Target | Achieved | Status |",
        "| :--- | :---: | :---: | :---: |",
        f"| Macro-F1 (7 known classes) | >= 0.85 | {metrics['macro_f1']:.4f} | "
        f"{_st(metrics['macro_f1'] >= 0.85)} |",
        f"| Recall — Scratch | >= 0.85 | {metrics['scratch_recall']:.4f} | "
        f"{_st(metrics['scratch_recall'] >= 0.85)} |",
        f"| Recall — Donut | >= 0.85 | {metrics['donut_recall']:.4f} | "
        f"{_st(metrics['donut_recall'] >= 0.85)} |",
        f"| Zero-Day AUROC (Near-full + Random) | >= 0.90 | {metrics['zero_day_auroc']:.4f} | "
        f"{_st(metrics['zero_day_auroc'] >= 0.90)} |",
        f"| False Alarm Rate (on `none`) | <= 0.0200 | {metrics['false_alarm_rate']:.4f} | "
        f"{_st(metrics['false_alarm_rate'] <= 0.02)} |",
        f"| Severity MAE (yield loss pts) | <= 4.00 | {metrics['severity_mae']:.4f} | "
        f"{_st(metrics['severity_mae'] <= 4.0)} |",
        f"| Grad-CAM Localization ({metrics['gradcam_checked']} maps) | >= 0.85 | "
        f"{metrics['gradcam_localization']:.4f} | "
        f"{_st(metrics['gradcam_localization'] >= 0.85)} |",
        "",
        "## 2. Experiment Matrix (Baseline + Focal Gamma, Ablations & Lambda_r Sweep)",
        *exp_lines,
        "",
        "## 3. Novelty Threshold Comparison (Section 5.4)",
        *thr_lines,
        "",
        "## 4. Focal-Loss & Masked MSE Justification",
        "- **Focal Loss (`gamma=2`):** Down-weights well-classified `none` wafers by ~400x at "
        "`p_t=0.95` while keeping full gradients on rare `Scratch` and `Donut` failures; "
        "checkpoints are tie-broken on Cost-Weighted Recall (`Scratch=5, Donut=4`).",
        "- **Masked Autoencoder MSE + Mahalanobis:** Outside-wafer corners are strictly masked "
        "out of `Omega` so circular geometry does not dilute novelty errors, and combining rank-"
        "normalized MSE with shrunk 256-D latent Mahalanobis (`lambda=1e-3`) + BH-FDR (`q=0.05`) "
        "controls lot-level false alarms.",
        "",
        "## 5. Generated Figures (`reports/figures/`)",
        "- `confusion_matrix.png`, `per_class_pr_curves.png`, `novelty_mse_histograms.png`, "
        "`novelty_roc_curve.png`, `gradcam_grid.png`, `reconstruction_examples.png`",
        "",
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    """CLI entrypoint for ``python -m waferguard.models.train``."""
    parser = argparse.ArgumentParser(description="Train WaferNet-Hybrid Week 2 suite.")
    parser.add_argument("--epochs", type=int, default=25, help="Max epochs per run")
    parser.add_argument("--batch-size", type=int, default=256, help="Batch size")
    parser.add_argument("--seed", type=int, default=2026, help="Deterministic seed")
    parser.add_argument("--quick-smoke", action="store_true", help="Fast 2-run smoke mode")
    args = parser.parse_args()

    run_week2_training(
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
        quick_smoke=args.quick_smoke,
    )


if __name__ == "__main__":
    main()
