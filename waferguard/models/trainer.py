"""WaferNetHybrid training loop with AMP, CosineAnnealingLR, and Macro-F1/CWR early stopping."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
from sklearn.metrics import f1_score, mean_absolute_error, recall_score
from torch.utils.data import DataLoader

from waferguard.core.logging import get_logger
from waferguard.data.loaders import KNOWN_CLASSES
from waferguard.models.dataset import CLASS_TO_IDX
from waferguard.models.losses import (
    WaferJointLoss,
    compute_cost_weighted_recall,
    masked_recon_mse_per_sample,
)
from waferguard.models.network import WaferNetHybrid

logger = get_logger(__name__)


@dataclass(frozen=True)
class TrainConfig:
    """Hyperparameters for a single WaferNetHybrid experiment run."""

    run_name: str = "wafernet_gamma2_full"
    epochs: int = 25
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-4
    focal_gamma: float = 2.0
    lambda_recon: float = 0.5
    lambda_severity: float = 0.25
    use_attention: bool = True
    use_sensor_fusion: bool = True
    use_aug: bool = True
    use_balanced_sampler: bool = True
    patience: int = 6
    seed: int = 2026
    use_amp: bool = True


@dataclass
class SplitPredictions:
    """Collected predictions, embeddings, and reconstruction MSE over a DataLoader."""

    y_true: npt.NDArray[np.int64]
    y_pred: npt.NDArray[np.int64]
    probs: npt.NDArray[np.float32]
    sev_true: npt.NDArray[np.float32]
    sev_pred: npt.NDArray[np.float32]
    recon_mse: npt.NDArray[np.float64]
    z: npt.NDArray[np.float64]


@dataclass
class TrainRunResult:
    """Trained checkpoint state, validation metrics, and epoch history."""

    config: TrainConfig
    best_epoch: int
    best_val_macro_f1: float
    best_val_cwr: float
    best_state_dict: dict[str, torch.Tensor]
    history: list[dict[str, float]] = field(default_factory=list)


def seed_everything(seed: int = 2026) -> None:
    """Seed NumPy and PyTorch RNGs deterministically."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.inference_mode()
def evaluate_loader(
    model: WaferNetHybrid,
    loader: DataLoader[Any],
    device: str = "cpu",
) -> SplitPredictions:
    """Run batched ``torch.inference_mode()`` evaluation over any split DataLoader."""
    model.eval()
    y_true_l: list[npt.NDArray[np.int64]] = []
    y_pred_l: list[npt.NDArray[np.int64]] = []
    probs_l: list[npt.NDArray[np.float32]] = []
    sev_t_l: list[npt.NDArray[np.float32]] = []
    sev_p_l: list[npt.NDArray[np.float32]] = []
    mse_l: list[npt.NDArray[np.float64]] = []
    z_l: list[npt.NDArray[np.float64]] = []

    for x_img, x_sen, y_cls, y_sev, _wids in loader:
        x_img = x_img.to(device, non_blocking=True)
        x_sen = x_sen.to(device, non_blocking=True)
        out = model(x_img, x_sen)
        prob = torch.softmax(out.logits, dim=-1)
        pred = torch.argmax(prob, dim=-1)
        wmask = (x_img[:, 0] + x_img[:, 1]) > 0.0
        rec_mse = masked_recon_mse_per_sample(out.recon, x_img[:, :2], wmask)

        y_true_l.append(y_cls.numpy().astype(np.int64))
        y_pred_l.append(pred.cpu().numpy().astype(np.int64))
        probs_l.append(prob.cpu().numpy().astype(np.float32))
        sev_t_l.append(y_sev.numpy().astype(np.float32))
        sev_p_l.append(out.severity.cpu().numpy().astype(np.float32))
        mse_l.append(rec_mse.cpu().numpy().astype(np.float64))
        z_l.append(out.z.cpu().numpy().astype(np.float64))

    return SplitPredictions(
        y_true=np.concatenate(y_true_l),
        y_pred=np.concatenate(y_pred_l),
        probs=np.concatenate(probs_l),
        sev_true=np.concatenate(sev_t_l),
        sev_pred=np.concatenate(sev_p_l),
        recon_mse=np.concatenate(mse_l),
        z=np.concatenate(z_l),
    )


def summarize_classification(preds: SplitPredictions) -> dict[str, float]:
    """Compute Macro-F1, CWR, Scratch/Donut recall, False Alarm Rate, and Severity MAE."""
    all_labels = list(range(len(KNOWN_CLASSES)))
    valid = preds.y_true >= 0
    yt = preds.y_true[valid]
    yp = preds.y_pred[valid]

    macro_f1 = float(f1_score(yt, yp, labels=all_labels, average="macro", zero_division=0))
    cwr = compute_cost_weighted_recall(yt, yp)
    recalls = recall_score(yt, yp, labels=all_labels, average=None, zero_division=0)
    none_idx = CLASS_TO_IDX["none"]
    none_mask = yt == none_idx
    far = float(np.mean(yp[none_mask] != none_idx)) if np.any(none_mask) else 0.0
    sev_mae = float(mean_absolute_error(preds.sev_true[valid], preds.sev_pred[valid]))

    return {
        "macro_f1": round(macro_f1, 4),
        "cwr": cwr,
        "scratch_recall": round(float(recalls[CLASS_TO_IDX["Scratch"]]), 4),
        "donut_recall": round(float(recalls[CLASS_TO_IDX["Donut"]]), 4),
        "false_alarm_rate": round(far, 4),
        "severity_mae": round(sev_mae, 4),
    }


def train_wafernet(
    model: WaferNetHybrid,
    train_loader: DataLoader[Any],
    val_loader: DataLoader[Any],
    alpha: torch.Tensor,
    cfg: TrainConfig,
    device: str = "cpu",
) -> TrainRunResult:
    """Train ``WaferNetHybrid`` with CosineAnnealingLR, optional AMP, and F1/CWR early stop."""
    seed_everything(cfg.seed)
    model.to(device)
    criterion = WaferJointLoss(
        alpha=alpha.to(device),
        gamma=cfg.focal_gamma,
        lambda_recon=cfg.lambda_recon,
        lambda_severity=cfg.lambda_severity,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(cfg.epochs, 1), eta_min=cfg.lr * 0.02
    )
    amp_enabled = cfg.use_amp and device.startswith("cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)

    best_f1 = -1.0
    best_cwr = -1.0
    best_epoch = 1
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        tr_batches = 0

        for x_img, x_sen, y_cls, y_sev, _wids in train_loader:
            x_img = x_img.to(device, non_blocking=True)
            x_sen = x_sen.to(device, non_blocking=True)
            y_cls = y_cls.to(device, non_blocking=True)
            y_sev = y_sev.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            amp_dev = "cuda" if amp_enabled else "cpu"
            with torch.amp.autocast(device_type=amp_dev, enabled=amp_enabled):
                out = model(x_img, x_sen)
                loss, _parts = criterion(out.logits, out.recon, out.severity, x_img, y_cls, y_sev)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            scaler.step(optimizer)
            scaler.update()

            tr_loss_sum += float(loss.detach().item())
            tr_batches += 1

        scheduler.step()
        val_preds = evaluate_loader(model, val_loader, device=device)
        val_m = summarize_classification(val_preds)
        avg_loss = tr_loss_sum / max(tr_batches, 1)

        history.append(
            {
                "epoch": float(epoch),
                "train_loss": round(avg_loss, 4),
                "val_macro_f1": val_m["macro_f1"],
                "val_cwr": val_m["cwr"],
                "val_sev_mae": val_m["severity_mae"],
            }
        )

        improved = (val_m["macro_f1"] > best_f1 + 1e-4) or (
            abs(val_m["macro_f1"] - best_f1) <= 1e-4 and val_m["cwr"] > best_cwr
        )
        if improved:
            best_f1 = val_m["macro_f1"]
            best_cwr = val_m["cwr"]
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= cfg.patience:
                break

    model.load_state_dict(best_state)
    return TrainRunResult(
        config=cfg,
        best_epoch=best_epoch,
        best_val_macro_f1=best_f1,
        best_val_cwr=best_cwr,
        best_state_dict=best_state,
        history=history,
    )
