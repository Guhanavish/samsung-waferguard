"""Focal Loss, masked reconstruction MSE, joint loss, and Cost-Weighted Recall (Sec 5.3-5.4)."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import torch
import torch.nn as nn
import torch.nn.functional as F

from waferguard.data.loaders import KNOWN_CLASSES

SCRAP_COST_WEIGHTS: dict[str, float] = {
    "Scratch": 5.0,
    "Donut": 4.0,
    "Edge-Ring": 3.0,
    "Center": 3.0,
    "Loc": 2.0,
    "Edge-Loc": 2.0,
    "none": 1.0,
}


def compute_inv_sqrt_alpha(
    class_counts: npt.NDArray[np.int64] | list[int],
) -> torch.Tensor:
    """Compute normalised inverse square-root class weights ``alpha_c`` (Section 5.3)."""
    counts = np.asarray(class_counts, dtype=np.float64)
    inv_sqrt = 1.0 / np.sqrt(np.maximum(counts, 1.0))
    alpha = inv_sqrt / np.mean(inv_sqrt)
    return torch.as_tensor(alpha, dtype=torch.float32)


class FocalLoss(nn.Module):
    """Multi-class Focal Loss ``FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)`` (Sec 5.3)."""

    def __init__(
        self,
        alpha: torch.Tensor | None = None,
        gamma: float = 2.0,
        eps: float = 1e-8,
    ) -> None:
        """Initialize FocalLoss with optional per-class ``alpha`` and focusing ``gamma``."""
        super().__init__()
        self.gamma = float(gamma)
        self.eps = float(eps)
        if alpha is not None:
            self.register_buffer("alpha", alpha.detach().clone().float())
        else:
            self.alpha: torch.Tensor | None = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute scalar Focal Loss over ``logits [B, C]`` and ``targets [B]``."""
        probs = F.softmax(logits, dim=-1)
        log_probs = torch.log(probs.clamp(min=self.eps))

        idx = targets.long().unsqueeze(1)
        p_t = probs.gather(1, idx).squeeze(1).clamp(min=self.eps, max=1.0)
        log_pt = log_probs.gather(1, idx).squeeze(1)

        loss = -((1.0 - p_t) ** self.gamma) * log_pt
        if self.alpha is not None:
            alpha_t = self.alpha.to(logits.device)[targets.long()]
            return (alpha_t * loss).sum() / alpha_t.sum().clamp(min=self.eps)
        return loss.mean()


def masked_recon_mse_per_sample(
    recon: torch.Tensor,
    target_2ch: torch.Tensor,
    wafer_mask: torch.Tensor,
) -> torch.Tensor:
    """Compute per-wafer masked MSE ``e = (1/|Omega|) sum_{(i,j) in Omega} ||x - x_hat||^2``."""
    mask = wafer_mask.unsqueeze(1) if wafer_mask.ndim == 3 else wafer_mask
    mask_f = (mask > 0).to(dtype=recon.dtype)
    sq_err = ((recon - target_2ch) ** 2).sum(dim=1, keepdim=True)
    masked_sum = (sq_err * mask_f).sum(dim=(1, 2, 3))
    omega_cnt = mask_f.sum(dim=(1, 2, 3)).clamp(min=1.0)
    return masked_sum / omega_cnt


def masked_recon_mse(
    recon: torch.Tensor,
    target_2ch: torch.Tensor,
    wafer_mask: torch.Tensor,
) -> torch.Tensor:
    """Batch mean of ``masked_recon_mse_per_sample``."""
    return masked_recon_mse_per_sample(recon, target_2ch, wafer_mask).mean()


class WaferJointLoss(nn.Module):
    """Joint multi-task loss ``L = FL + lambda_r * MSE_mask + lambda_s * Huber(severity)``."""

    def __init__(
        self,
        alpha: torch.Tensor | None = None,
        gamma: float = 2.0,
        lambda_recon: float = 0.5,
        lambda_severity: float = 0.25,
        huber_delta: float = 5.0,
    ) -> None:
        """Configure component weights for classification, reconstruction, and severity."""
        super().__init__()
        self.focal = FocalLoss(alpha=alpha, gamma=gamma)
        self.lambda_recon = float(lambda_recon)
        self.lambda_severity = float(lambda_severity)
        self.huber = nn.HuberLoss(delta=huber_delta)

    def forward(
        self,
        logits: torch.Tensor,
        recon: torch.Tensor,
        severity: torch.Tensor,
        x_img: torch.Tensor,
        y_cls: torch.Tensor,
        y_sev: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute total joint loss and detached per-component scalars."""
        loss_cls = self.focal(logits, y_cls)
        wafer_mask = (x_img[:, 0] + x_img[:, 1]) > 0.0
        loss_rec = masked_recon_mse(recon, x_img[:, :2], wafer_mask)
        loss_sev = self.huber(severity, y_sev)
        total = loss_cls + self.lambda_recon * loss_rec + self.lambda_severity * loss_sev
        parts = {
            "loss_total": float(total.detach().item()),
            "loss_cls": float(loss_cls.detach().item()),
            "loss_recon": float(loss_rec.detach().item()),
            "loss_sev": float(loss_sev.detach().item()),
        }
        return total, parts


def compute_cost_weighted_recall(
    y_true: npt.NDArray[np.int64],
    y_pred: npt.NDArray[np.int64],
    class_names: tuple[str, ...] = KNOWN_CLASSES,
) -> float:
    """Compute Cost-Weighted Recall ``CWR = sum_c w_c * Recall_c / sum_c w_c`` (Sec 5.3)."""
    num = 0.0
    den = 0.0
    for idx, cname in enumerate(class_names):
        w = SCRAP_COST_WEIGHTS.get(cname, 1.0)
        mask = y_true == idx
        if not np.any(mask):
            continue
        num += w * float(np.mean(y_pred[mask] == idx))
        den += w
    return round(num / max(den, 1e-12), 4)
