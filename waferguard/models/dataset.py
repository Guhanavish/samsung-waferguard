"""MemmapWaferDataset, rotation/flip augmentations, SensorStandardizer, and balanced sampler."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, WeightedRandomSampler

from waferguard.data.loaders import KNOWN_CLASSES

CLASS_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(KNOWN_CLASSES)}
IDX_TO_CLASS: dict[int, str] = {i: name for i, name in enumerate(KNOWN_CLASSES)}
SampleItem = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, str]


class SensorStandardizer:
    """Leak-free z-score standardizer for the 48-D chamber sensor summary (fit on train only)."""

    def __init__(
        self,
        feature_cols: list[str] | None = None,
        mean: npt.NDArray[np.float32] | None = None,
        std: npt.NDArray[np.float32] | None = None,
    ) -> None:
        """Initialize empty or pre-fitted standardizer."""
        self.feature_cols = feature_cols or []
        self.mean = mean
        self.std = std

    def fit(self, df: pd.DataFrame) -> SensorStandardizer:
        """Fit per-column mean and std strictly on the training split."""
        self.feature_cols = [c for c in df.columns if c not in {"wafer_id", "lot_id"}]
        mat = df[self.feature_cols].to_numpy(dtype=np.float32)
        mean = np.nanmean(mat, axis=0)
        std = np.nanstd(mat, axis=0)
        mean = np.where(np.isfinite(mean), mean, 0.0)
        std = np.where(np.isfinite(std) & (std > 1e-6), std, 1.0)
        self.mean = mean.astype(np.float32)
        self.std = std.astype(np.float32)
        return self

    def transform(self, df: pd.DataFrame, target_dim: int = 48) -> npt.NDArray[np.float32]:
        """Transform DataFrame into clipped z-scored float32 array ``[N, target_dim]``."""
        if self.mean is None or self.std is None:
            raise RuntimeError("SensorStandardizer must be fitted before transform().")
        mat = df[self.feature_cols].to_numpy(dtype=np.float32)
        mat = np.where(np.isfinite(mat), mat, self.mean[None, :])
        z = np.clip((mat - self.mean[None, :]) / self.std[None, :], -6.0, 6.0).astype(np.float32)
        if z.shape[1] < target_dim:
            pad = np.zeros((z.shape[0], target_dim - z.shape[1]), dtype=np.float32)
            z = np.concatenate([z, pad], axis=1)
        elif z.shape[1] > target_dim:
            z = z[:, :target_dim]
        return z

    def to_dict(self) -> dict[str, Any]:
        """Serialize parameters to JSON-friendly dict."""
        if self.mean is None or self.std is None:
            raise RuntimeError("Standardizer not fitted.")
        return {
            "feature_cols": self.feature_cols,
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> SensorStandardizer:
        """Restore standardizer from serialized dict."""
        return cls(
            feature_cols=list(payload["feature_cols"]),
            mean=np.asarray(payload["mean"], dtype=np.float32),
            std=np.asarray(payload["std"], dtype=np.float32),
        )


def augment_wafer_tensor(
    x: torch.Tensor,
    rng: np.random.Generator,
    max_small_angle_deg: float = 15.0,
    pass_dropout_p: float = 0.02,
) -> torch.Tensor:
    """Apply symmetry-preserving wafer augmentations on-the-fly (PRD Week 2 Mon)."""
    out = x
    k = int(rng.integers(0, 4))
    if k > 0:
        out = torch.rot90(out, k=k, dims=(1, 2))
    if rng.random() < 0.5:
        out = torch.flip(out, dims=(2,))
    if rng.random() < 0.5:
        out = torch.flip(out, dims=(1,))

    angle_deg = float(rng.uniform(-max_small_angle_deg, max_small_angle_deg))
    if abs(angle_deg) > 1.0:
        rad = math.radians(angle_deg)
        cos_a, sin_a = math.cos(rad), math.sin(rad)
        theta = torch.tensor([[[cos_a, -sin_a, 0.0], [sin_a, cos_a, 0.0]]], dtype=out.dtype)
        grid = F.affine_grid(
            theta,
            size=(1, out.shape[0], out.shape[1], out.shape[2]),
            align_corners=False,
        )
        out = F.grid_sample(
            out.unsqueeze(0),
            grid,
            mode="nearest",
            padding_mode="zeros",
            align_corners=False,
        ).squeeze(0)

    if pass_dropout_p > 0.0:
        drop_mask = torch.from_numpy(rng.random((out.shape[1], out.shape[2])) < pass_dropout_p)
        ch0 = out[0].clone()
        ch0[drop_mask] = 0.0
        out = torch.stack([ch0, out[1], out[2]], dim=0)

    return out


class MemmapWaferDataset(Dataset[SampleItem]):
    """Memory-flat PyTorch Dataset streaming one row at a time from ``wafer_maps.npy``."""

    def __init__(
        self,
        memmap_path: Path,
        index_df: pd.DataFrame,
        sensor_matrix: npt.NDArray[np.float32],
        augment: bool = False,
        seed: int = 2026,
    ) -> None:
        """Initialize memmap dataset metadata without loading all maps into RAM."""
        self.memmap_path = Path(memmap_path)
        self._mm: npt.NDArray[np.uint8] | None = None
        self.rows = index_df["row"].to_numpy(dtype=np.int64)
        self.wafer_ids = index_df["wafer_id"].astype(str).to_numpy()
        self.labels = np.asarray(
            [CLASS_TO_IDX.get(str(c), -1) for c in index_df["failure_type"].astype(str)],
            dtype=np.int64,
        )
        self.severities = (index_df["fail_ratio"].to_numpy(dtype=np.float32) * 100.0).astype(
            np.float32
        )
        self.sensors = sensor_matrix.astype(np.float32)
        self.augment = augment
        self._rng = np.random.default_rng(seed)

    def _get_mm(self) -> npt.NDArray[np.uint8]:
        """Lazily open read-only memmap per worker process."""
        if self._mm is None:
            self._mm = np.load(self.memmap_path, mmap_mode="r")
        return self._mm

    def __len__(self) -> int:
        """Return total number of wafers in this split."""
        return len(self.rows)

    def __getitem__(self, idx: int) -> SampleItem:
        """Read one uint8 row from memmap and convert to float32 on demand."""
        mm = self._get_mm()
        raw = np.array(mm[self.rows[idx]], dtype=np.float32, copy=True)
        raw[2] /= 255.0
        img_t = torch.from_numpy(raw)
        if self.augment:
            img_t = augment_wafer_tensor(img_t, self._rng)
        sen_t = torch.from_numpy(self.sensors[idx].copy())
        cls_t = torch.tensor(int(self.labels[idx]), dtype=torch.long)
        sev_t = torch.tensor(float(self.severities[idx]), dtype=torch.float32)
        return img_t, sen_t, cls_t, sev_t, str(self.wafer_ids[idx])


def build_class_balanced_sampler(
    labels: npt.NDArray[np.int64],
    power: float = 0.5,
) -> WeightedRandomSampler:
    """Build inverse-frequency ``WeightedRandomSampler`` to counter severe class imbalance."""
    valid = labels >= 0
    counts = np.bincount(labels[valid], minlength=len(KNOWN_CLASSES)).astype(np.float64)
    class_w = 1.0 / np.power(np.maximum(counts, 1.0), power)
    sample_w = np.where(valid, class_w[np.maximum(labels, 0)], 0.0)
    return WeightedRandomSampler(
        weights=torch.as_tensor(sample_w, dtype=torch.double),
        num_samples=len(labels),
        replacement=True,
    )
