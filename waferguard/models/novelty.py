"""Autoencoder MSE + shrunk Mahalanobis novelty detector & BH-FDR control (Section 5.4)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from sklearn.metrics import roc_auc_score

from waferguard.domain.descriptors import NoveltyVerdict


def benjamini_hochberg_fdr(
    p_values: npt.NDArray[np.float64],
    q: float = 0.05,
) -> npt.NDArray[np.bool_]:
    """Benjamini-Hochberg step-up procedure controlling FDR at level ``q`` across a lot."""
    m = len(p_values)
    if m == 0:
        return np.zeros(0, dtype=bool)
    order = np.argsort(p_values)
    sorted_p = p_values[order]
    thresholds = (np.arange(1, m + 1, dtype=np.float64) / float(m)) * q
    passed = np.where(sorted_p <= thresholds)[0]
    rejected = np.zeros(m, dtype=bool)
    if len(passed) > 0:
        rejected[order[: int(passed[-1]) + 1]] = True
    return rejected


@dataclass
class NoveltyThresholds:
    """Fitted thresholds comparing k-sigma, percentile, and combined Mahalanobis + MSE."""

    mu_mse: float
    sigma_mse: float
    k_sigma: dict[str, float]
    percentiles: dict[str, float]
    combined_threshold: float
    fdr_q: float = 0.05


class NoveltyDetector:
    """Combines masked autoencoder MSE and shrunk latent Mahalanobis distance (Sec 5.4)."""

    def __init__(self, shrinkage: float = 1e-3, fdr_q: float = 0.05) -> None:
        """Initialize detector with covariance shrinkage ``lambda`` and BH-FDR ``q``."""
        self.shrinkage = float(shrinkage)
        self.fdr_q = float(fdr_q)
        self.mu_z: npt.NDArray[np.float64] | None = None
        self.inv_cov: npt.NDArray[np.float64] | None = None
        self.val_mse_sorted: npt.NDArray[np.float64] | None = None
        self.val_mahal_sorted: npt.NDArray[np.float64] | None = None
        self.val_combined_sorted: npt.NDArray[np.float64] | None = None
        self.thresholds: NoveltyThresholds | None = None

    def fit(
        self,
        val_mse: npt.NDArray[np.float64],
        val_z: npt.NDArray[np.float64],
        target_far: float = 0.015,
    ) -> NoveltyDetector:
        """Fit MSE statistics, shrunk Mahalanobis inverse covariance, and empirical CDFs."""
        mse = np.asarray(val_mse, dtype=np.float64)
        z = np.asarray(val_z, dtype=np.float64)
        dim = z.shape[1]

        self.mu_z = np.mean(z, axis=0)
        centered = z - self.mu_z[None, :]
        cov = (centered.T @ centered) / max(len(z) - 1, 1)
        self.inv_cov = np.linalg.inv(cov + self.shrinkage * np.eye(dim, dtype=np.float64))

        val_mahal = self.mahalanobis_sq(z)
        self.val_mse_sorted = np.sort(mse)
        self.val_mahal_sorted = np.sort(val_mahal)

        combined_val = self.combined_score(mse, val_mahal)
        self.val_combined_sorted = np.sort(combined_val)

        mu_e = float(np.mean(mse))
        sig_e = max(float(np.std(mse)), 1e-8)
        k_sig = {f"k{k}": round(mu_e + k * sig_e, 6) for k in (2, 3, 4)}
        pcts = {
            f"p{str(p).replace('.', '_')}": round(float(np.percentile(mse, p)), 6)
            for p in (98.0, 99.0, 99.5)
        }
        comb_thr = float(np.quantile(combined_val, 1.0 - target_far))
        self.thresholds = NoveltyThresholds(
            mu_mse=round(mu_e, 6),
            sigma_mse=round(sig_e, 6),
            k_sigma=k_sig,
            percentiles=pcts,
            combined_threshold=round(comb_thr, 6),
            fdr_q=self.fdr_q,
        )
        return self

    def mahalanobis_sq(self, z: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Compute squared Mahalanobis distance ``d^2(z) = (z-mu)^T Sigma^-1 (z-mu)``."""
        if self.mu_z is None or self.inv_cov is None:
            raise RuntimeError("NoveltyDetector must be fitted first.")
        diff = np.asarray(z, dtype=np.float64) - self.mu_z[None, :]
        return np.maximum(np.einsum("bi,ij,bj->b", diff, self.inv_cov, diff), 0.0)

    def _empirical_rank(
        self, values: npt.NDArray[np.float64], ref_sorted: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        """Map raw scores into ``[0, 1]`` empirical CDF ranks against validation reference."""
        ranks = np.searchsorted(ref_sorted, values, side="right").astype(np.float64)
        return ranks / max(float(len(ref_sorted)), 1.0)

    def combined_score(
        self,
        mse: npt.NDArray[np.float64],
        mahal_sq: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.float64]:
        """Average of rank-normalised reconstruction MSE and Mahalanobis scores (Sec 5.4)."""
        if self.val_mse_sorted is None or self.val_mahal_sorted is None:
            raise RuntimeError("NoveltyDetector must be fitted first.")
        r_mse = self._empirical_rank(np.asarray(mse, dtype=np.float64), self.val_mse_sorted)
        r_mah = self._empirical_rank(np.asarray(mahal_sq, dtype=np.float64), self.val_mahal_sorted)
        return 0.5 * (r_mse + r_mah)

    def empirical_p_values(
        self, combined_scores: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        """Empirical p-value = share of validation known scores ``>= score`` (Sec 5.4)."""
        if self.val_combined_sorted is None:
            raise RuntimeError("NoveltyDetector must be fitted first.")
        n_val = len(self.val_combined_sorted)
        ge_count = n_val - np.searchsorted(self.val_combined_sorted, combined_scores, side="left")
        return (ge_count + 1.0) / float(n_val + 1.0)

    def score_batch(
        self,
        mse: npt.NDArray[np.float64],
        z: npt.NDArray[np.float64],
        use_fdr: bool = False,
    ) -> list[NoveltyVerdict]:
        """Score a batch of wafers and emit ``NoveltyVerdict`` objects."""
        if self.thresholds is None:
            raise RuntimeError("NoveltyDetector must be fitted first.")
        mse_arr = np.asarray(mse, dtype=np.float64)
        mah_arr = self.mahalanobis_sq(z)
        comb = self.combined_score(mse_arr, mah_arr)
        if use_fdr and len(comb) >= 2:
            flags = benjamini_hochberg_fdr(self.empirical_p_values(comb), q=self.fdr_q)
        else:
            flags = comb > self.thresholds.combined_threshold
        return [
            NoveltyVerdict(
                recon_mse=round(float(m_v), 6),
                mahalanobis=round(float(d_v), 3),
                score=round(float(c_v), 4),
                is_novel=bool(f_v),
            )
            for m_v, d_v, c_v, f_v in zip(mse_arr, mah_arr, comb, flags, strict=True)
        ]

    def evaluate_zero_day(
        self,
        known_mse: npt.NDArray[np.float64],
        known_z: npt.NDArray[np.float64],
        zd_mse: npt.NDArray[np.float64],
        zd_z: npt.NDArray[np.float64],
        known_none_mask: npt.NDArray[np.bool_] | None = None,
    ) -> dict[str, Any]:
        """Compute zero-day AUROC and false-alarm rates across all thresholding methods."""
        if self.thresholds is None:
            raise RuntimeError("NoveltyDetector must be fitted first.")
        k_mah = self.mahalanobis_sq(known_z)
        z_mah = self.mahalanobis_sq(zd_z)
        k_comb = self.combined_score(known_mse, k_mah)
        z_comb = self.combined_score(zd_mse, z_mah)

        y_bin = np.concatenate([np.zeros(len(k_comb)), np.ones(len(z_comb))])
        auroc_mse = float(roc_auc_score(y_bin, np.concatenate([known_mse, zd_mse])))
        auroc_mah = float(roc_auc_score(y_bin, np.concatenate([k_mah, z_mah])))
        auroc_comb = float(roc_auc_score(y_bin, np.concatenate([k_comb, z_comb])))

        none_mask = (
            known_none_mask
            if (known_none_mask is not None and np.any(known_none_mask))
            else np.ones(len(k_comb), dtype=bool)
        )
        far_combined = float(np.mean(k_comb[none_mask] > self.thresholds.combined_threshold))
        zd_tpr = float(np.mean(z_comb > self.thresholds.combined_threshold))

        method_table: dict[str, dict[str, float]] = {}
        for name, thr in {**self.thresholds.k_sigma, **self.thresholds.percentiles}.items():
            method_table[name] = {
                "threshold": round(float(thr), 6),
                "far_on_none": round(float(np.mean(known_mse[none_mask] > thr)), 4),
                "zero_day_recall": round(float(np.mean(zd_mse > thr)), 4),
            }
        method_table["combined_mse_mahalanobis"] = {
            "threshold": round(self.thresholds.combined_threshold, 4),
            "far_on_none": round(far_combined, 4),
            "zero_day_recall": round(zd_tpr, 4),
        }
        return {
            "auroc_mse": round(auroc_mse, 4),
            "auroc_mahalanobis": round(auroc_mah, 4),
            "auroc_combined": round(auroc_comb, 4),
            "far_on_none": round(far_combined, 4),
            "zero_day_recall": round(zd_tpr, 4),
            "methods": method_table,
        }

    def save(self, out_dir: Path) -> Path:
        """Persist fitted novelty statistics and thresholds JSON."""
        if (
            self.mu_z is None
            or self.inv_cov is None
            or self.val_mse_sorted is None
            or self.val_mahal_sorted is None
            or self.val_combined_sorted is None
            or self.thresholds is None
        ):
            raise RuntimeError("Cannot save unfitted NoveltyDetector.")
        out_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_dir / "novelty_stats.npz",
            mu_z=self.mu_z,
            inv_cov=self.inv_cov,
            val_mse_sorted=self.val_mse_sorted,
            val_mahal_sorted=self.val_mahal_sorted,
            val_combined_sorted=self.val_combined_sorted,
        )
        thr_payload = {
            "shrinkage": self.shrinkage,
            "fdr_q": self.fdr_q,
            "mu_mse": self.thresholds.mu_mse,
            "sigma_mse": self.thresholds.sigma_mse,
            "k_sigma": self.thresholds.k_sigma,
            "percentiles": self.thresholds.percentiles,
            "combined_threshold": self.thresholds.combined_threshold,
        }
        thr_path = out_dir / "thresholds.json"
        thr_path.write_text(json.dumps(thr_payload, indent=2) + "\n", encoding="utf-8")
        return thr_path

    @classmethod
    def load(cls, src_dir: Path) -> NoveltyDetector:
        """Restore a persisted ``NoveltyDetector``."""
        meta = json.loads((src_dir / "thresholds.json").read_text(encoding="utf-8"))
        arrays = np.load(src_dir / "novelty_stats.npz")
        det = cls(shrinkage=float(meta["shrinkage"]), fdr_q=float(meta["fdr_q"]))
        det.mu_z = arrays["mu_z"].astype(np.float64)
        det.inv_cov = arrays["inv_cov"].astype(np.float64)
        det.val_mse_sorted = arrays["val_mse_sorted"].astype(np.float64)
        det.val_mahal_sorted = arrays["val_mahal_sorted"].astype(np.float64)
        det.val_combined_sorted = arrays["val_combined_sorted"].astype(np.float64)
        det.thresholds = NoveltyThresholds(
            mu_mse=float(meta["mu_mse"]),
            sigma_mse=float(meta["sigma_mse"]),
            k_sigma=dict(meta["k_sigma"]),
            percentiles=dict(meta["percentiles"]),
            combined_threshold=float(meta["combined_threshold"]),
            fdr_q=float(meta["fdr_q"]),
        )
        return det
