"""Polar-feature Gradient Boosting baseline for Week 2 comparison (LightGBM / HistGBDT)."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import f1_score, mean_absolute_error, recall_score

from waferguard.core.logging import get_logger
from waferguard.data.loaders import KNOWN_CLASSES
from waferguard.models.dataset import CLASS_TO_IDX
from waferguard.models.losses import compute_cost_weighted_recall

logger = get_logger(__name__)


def _select_polar_columns(polar_df: pd.DataFrame) -> list[str]:
    """Return numeric polar feature columns excluding IDs/row indices."""
    return [c for c in polar_df.columns if c not in {"wafer_id", "row", "lot_id"}]


def run_polar_gbdt_baseline(
    index_df: pd.DataFrame,
    polar_df: pd.DataFrame,
    seed: int = 2026,
) -> dict[str, Any]:
    """Train polar-feature GBDT classifier + severity regressor on train, eval on val & test."""
    merged = index_df[["wafer_id", "row", "failure_type", "split", "fail_ratio"]].merge(
        polar_df, on=["wafer_id", "row"], how="inner"
    )
    feat_cols = _select_polar_columns(polar_df)

    def _slice(
        split_name: str,
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64], npt.NDArray[np.float32]]:
        sub = merged.loc[merged["split"].astype(str) == split_name]
        x_m = sub[feat_cols].to_numpy(dtype=np.float32)
        y_c = np.asarray(
            [CLASS_TO_IDX.get(str(v), -1) for v in sub["failure_type"].astype(str)],
            dtype=np.int64,
        )
        y_s = (sub["fail_ratio"].to_numpy(dtype=np.float32) * 100.0).astype(np.float32)
        valid = y_c >= 0
        return x_m[valid], y_c[valid], y_s[valid]

    x_tr, y_tr, s_tr = _slice("train")
    x_va, y_va, s_va = _slice("val")
    x_te, y_te, s_te = _slice("test")

    clf: Any
    reg: Any
    backend = "hist_gbdt"
    try:
        import lightgbm as lgb

        clf = lgb.LGBMClassifier(
            n_estimators=250,
            learning_rate=0.05,
            num_leaves=31,
            class_weight="balanced",
            random_state=seed,
            verbose=-1,
        )
        reg = lgb.LGBMRegressor(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=31,
            random_state=seed,
            verbose=-1,
        )
        backend = "lightgbm"
    except ImportError:
        clf = HistGradientBoostingClassifier(
            max_iter=150, learning_rate=0.06, max_depth=6, random_state=seed
        )
        reg = HistGradientBoostingRegressor(
            max_iter=150, learning_rate=0.06, max_depth=6, random_state=seed
        )

    clf.fit(x_tr, y_tr)
    reg.fit(x_tr, s_tr)

    va_pred = np.asarray(clf.predict(x_va), dtype=np.int64)
    te_pred = np.asarray(clf.predict(x_te), dtype=np.int64)
    te_sev = np.asarray(reg.predict(x_te), dtype=np.float32)

    all_labels = list(range(len(KNOWN_CLASSES)))
    val_macro_f1 = float(
        f1_score(y_va, va_pred, labels=all_labels, average="macro", zero_division=0)
    )
    test_macro_f1 = float(
        f1_score(y_te, te_pred, labels=all_labels, average="macro", zero_division=0)
    )
    per_rec = recall_score(y_te, te_pred, labels=all_labels, average=None, zero_division=0)
    none_idx = CLASS_TO_IDX["none"]
    none_mask = y_te == none_idx
    far = float(np.mean(te_pred[none_mask] != none_idx)) if np.any(none_mask) else 0.0

    result = {
        "run_name": "baseline_polar_gbdt",
        "backend": backend,
        "setting": f"Polar({len(feat_cols)}f) + {backend}",
        "val_macro_f1": round(val_macro_f1, 4),
        "val_cwr": compute_cost_weighted_recall(y_va, va_pred),
        "test_macro_f1": round(test_macro_f1, 4),
        "test_cwr": compute_cost_weighted_recall(y_te, te_pred),
        "scratch_recall": round(float(per_rec[CLASS_TO_IDX["Scratch"]]), 4),
        "donut_recall": round(float(per_rec[CLASS_TO_IDX["Donut"]]), 4),
        "false_alarm_rate": round(far, 4),
        "severity_mae": round(float(mean_absolute_error(s_te, te_sev)), 4),
        "zero_day_auroc": 0.5,
    }
    logger.info(
        "Baseline (%s) | val_F1=%.4f | test_F1=%.4f | Scratch=%.3f | Donut=%.3f",
        backend,
        result["val_macro_f1"],
        result["test_macro_f1"],
        result["scratch_recall"],
        result["donut_recall"],
    )
    return result
