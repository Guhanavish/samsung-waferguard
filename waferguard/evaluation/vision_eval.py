"""Week 2 vision & novelty evaluation plotting utilities (all 6 PRD figures)."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import numpy.typing as npt
import torch
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from waferguard.data.loaders import KNOWN_CLASSES
from waferguard.models.gradcam import WaferGradCAM
from waferguard.models.network import WaferNetHybrid


def plot_confusion_matrix(
    y_true: npt.NDArray[np.int64],
    y_pred: npt.NDArray[np.int64],
    out_path: Path,
) -> Path:
    """Save normalized 7x7 confusion matrix figure."""
    labels = list(range(len(KNOWN_CLASSES)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    fig, ax = plt.subplots(figsize=(7.6, 6.2))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    ax.set_xticks(labels)
    ax.set_yticks(labels)
    ax.set_xticklabels(KNOWN_CLASSES, rotation=30, ha="right")
    ax.set_yticklabels(KNOWN_CLASSES)
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")
    ax.set_title("WaferNet-Hybrid — Normalized Confusion Matrix (Test Split)")
    for i in range(len(labels)):
        for j in range(len(labels)):
            val = cm_norm[i, j]
            txt_c = "white" if val > 0.55 else "black"
            ax.text(
                j,
                i,
                f"{val:.2f}\n({cm[i, j]})",
                ha="center",
                va="center",
                color=txt_c,
                fontsize=7.5,
            )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_per_class_pr_curves(
    y_true: npt.NDArray[np.int64],
    probs: npt.NDArray[np.float32],
    out_path: Path,
) -> Path:
    """Save one-vs-rest Precision-Recall curves for all 7 known classes."""
    fig, ax = plt.subplots(figsize=(8.0, 5.4))
    for idx, cname in enumerate(KNOWN_CLASSES):
        y_bin = (y_true == idx).astype(np.int32)
        if not np.any(y_bin):
            continue
        prec, rec, _ = precision_recall_curve(y_bin, probs[:, idx])
        ap = float(average_precision_score(y_bin, probs[:, idx]))
        ax.plot(rec, prec, lw=1.8, label=f"{cname} (AP={ap:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("WaferNet-Hybrid — Per-Class Precision-Recall Curves (Test Split)")
    ax.legend(loc="lower left", fontsize=8.5)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_novelty_histograms_and_roc(
    known_mse: npt.NDArray[np.float64],
    zd_mse: npt.NDArray[np.float64],
    known_comb: npt.NDArray[np.float64],
    zd_comb: npt.NDArray[np.float64],
    hist_path: Path,
    roc_path: Path,
) -> tuple[Path, Path]:
    """Save MSE histogram (known vs zero-day) and combined novelty ROC curve."""
    hist_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    ax.hist(known_mse, bins=30, alpha=0.65, density=True, label="Known Test", color="#1f77b4")
    if len(zd_mse) > 0:
        ax.hist(zd_mse, bins=25, alpha=0.65, density=True, label="Zero-Day", color="#d62728")
    ax.set_xlabel("Masked Autoencoder Reconstruction MSE")
    ax.set_ylabel("Density")
    ax.set_title("Masked Autoencoder Reconstruction Error: Known vs. Zero-Day")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(hist_path, dpi=150)
    plt.close(fig)

    fig2, ax2 = plt.subplots(figsize=(6.8, 5.2))
    if len(zd_comb) > 0:
        y_bin = np.concatenate([np.zeros(len(known_comb)), np.ones(len(zd_comb))])
        for name, k_s, z_s, col in (
            ("Masked MSE", known_mse, zd_mse, "#1f77b4"),
            ("Combined (MSE + Mahalanobis)", known_comb, zd_comb, "#d62728"),
        ):
            scores = np.concatenate([k_s, z_s])
            fpr, tpr, _ = roc_curve(y_bin, scores)
            auc_v = float(roc_auc_score(y_bin, scores))
            ax2.plot(fpr, tpr, lw=2.0, label=f"{name} (AUROC={auc_v:.3f})", color=col)
    ax2.plot([0, 1], [0, 1], linestyle="--", color="gray", lw=1.0)
    ax2.set_xlabel("False Positive Rate")
    ax2.set_ylabel("True Positive Rate (Zero-Day Recall)")
    ax2.set_title("Zero-Day Novelty Detection ROC (Near-full + Random vs. Known)")
    ax2.legend(loc="lower right")
    ax2.grid(alpha=0.3)
    fig2.tight_layout()
    fig2.savefig(roc_path, dpi=150)
    plt.close(fig2)
    return hist_path, roc_path


def _render_wafer_rgb(img_3ch: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """Render pass/fail wafer map as RGB (white outside, light blue pass, crimson fail)."""
    rgb = np.full((64, 64, 3), 0.96, dtype=np.float32)
    rgb[img_3ch[0] > 0.5] = [0.76, 0.86, 0.96]
    rgb[img_3ch[1] > 0.5] = [0.80, 0.14, 0.18]
    return rgb


def plot_gradcam_grid(
    model: WaferNetHybrid,
    images: torch.Tensor,
    sensors: torch.Tensor,
    labels: npt.NDArray[np.int64],
    out_path: Path,
    device: str = "cpu",
) -> Path:
    """Plot 2 Grad-CAM overlays per known class (7x2 grid) per PRD Week 2 deliverables."""
    gcam = WaferGradCAM(model)
    n_classes = len(KNOWN_CLASSES)
    fig, axes = plt.subplots(n_classes, 4, figsize=(10.5, 2.1 * n_classes))
    for r in range(n_classes):
        idxs = np.where(labels == r)[0][:2]
        for slot in range(2):
            ax_raw = axes[r, slot * 2]
            ax_cam = axes[r, slot * 2 + 1]
            ax_raw.axis("off")
            ax_cam.axis("off")
            if slot >= len(idxs):
                continue
            i = int(idxs[slot])
            res = gcam.generate(images[i].to(device), sensors[i].to(device), target_class=r)
            rgb = _render_wafer_rgb(images[i].cpu().numpy())
            ax_raw.imshow(rgb)
            ax_raw.set_title(f"{KNOWN_CLASSES[r]} #{slot + 1}", fontsize=8.5)
            ax_cam.imshow(rgb)
            ax_cam.imshow(res.heatmap, cmap="jet", alpha=0.45, vmin=0.0, vmax=1.0)
            ax_cam.scatter([res.peak_rc[1]], [res.peak_rc[0]], c="yellow", s=18, marker="x")
            ax_cam.set_title(f"CAM peak {res.peak_rc}", fontsize=8.0)

    fig.suptitle("WaferNet-Hybrid — Grad-CAM Overlays (2 Examples per Known Class)", fontsize=11)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return out_path


@torch.inference_mode()
def plot_reconstruction_examples(
    model: WaferNetHybrid,
    known_imgs: torch.Tensor,
    known_sens: torch.Tensor,
    zd_imgs: torch.Tensor,
    zd_sens: torch.Tensor,
    out_path: Path,
    device: str = "cpu",
) -> Path:
    """Plot side-by-side input fail channel vs decoder reconstruction for known and zero-day."""
    model.eval()
    samples: list[tuple[str, torch.Tensor, torch.Tensor]] = []
    for i in range(min(3, len(known_imgs))):
        samples.append((f"Known #{i + 1}", known_imgs[i], known_sens[i]))
    for i in range(min(3, len(zd_imgs))):
        samples.append((f"Zero-Day #{i + 1}", zd_imgs[i], zd_sens[i]))

    n_rows = max(len(samples), 1)
    fig, axes = plt.subplots(n_rows, 3, figsize=(8.4, 2.3 * n_rows))
    if n_rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for r, (label, img_t, sen_t) in enumerate(samples):
        out = model(img_t.unsqueeze(0).to(device), sen_t.unsqueeze(0).to(device))
        inp_fail = img_t[1].cpu().numpy()
        rec_fail = out.recon[0, 1].cpu().numpy()
        wmask = (img_t[0] + img_t[1]).cpu().numpy() > 0.0
        err = np.where(wmask, (inp_fail - rec_fail) ** 2, 0.0)
        mean_e = float(err[wmask].mean()) if np.any(wmask) else 0.0

        for c, (arr, title, cmap) in enumerate(
            [
                (inp_fail, f"{label} Input Fail", "Reds"),
                (rec_fail, "Decoder Recon", "Reds"),
                (err, f"Masked Err (mean={mean_e:.3f})", "inferno"),
            ]
        ):
            axes[r, c].imshow(arr, cmap=cmap, vmin=0.0, vmax=1.0)
            axes[r, c].set_title(title, fontsize=8.5)
            axes[r, c].axis("off")

    fig.suptitle("WaferNet-Hybrid — Autoencoder Reconstructions (Known vs. Zero-Day)", fontsize=11)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return out_path
