"""Grad-CAM spatial explainability on WaferNetHybrid last residual block (PRD Section 5.5)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F
from scipy.ndimage import binary_dilation

from waferguard.models.network import WaferNetHybrid


@dataclass(frozen=True)
class GradCAMResult:
    """Grad-CAM heatmap ``[64, 64]`` in ``[0, 1]`` and peak coordinate ``(row, col)``."""

    heatmap: npt.NDArray[np.float32]
    peak_rc: tuple[int, int]
    target_class: int


class WaferGradCAM:
    """Computes Grad-CAM ``L_c = ReLU(sum_k alpha_k * A^k)`` on ``model.last_res_block``."""

    def __init__(self, model: WaferNetHybrid) -> None:
        """Bind Grad-CAM to a ``WaferNetHybrid`` instance."""
        self.model = model

    def generate(
        self,
        x_img: torch.Tensor,
        x_sensor: torch.Tensor | None = None,
        target_class: int | None = None,
    ) -> GradCAMResult:
        """Generate a ``[64, 64]`` Grad-CAM heatmap and peak coordinate for one wafer."""
        img = x_img.unsqueeze(0) if x_img.ndim == 3 else x_img[:1]
        sen = (
            x_sensor.unsqueeze(0)
            if (x_sensor is not None and x_sensor.ndim == 1)
            else x_sensor
        )

        activations: list[torch.Tensor] = []
        gradients: list[torch.Tensor] = []

        def _fwd_hook(_mod: torch.nn.Module, _inp: object, out: torch.Tensor) -> None:
            activations.append(out)
            if out.requires_grad:
                out.register_hook(lambda grad: gradients.append(grad))

        was_training = self.model.training
        self.model.eval()
        handle = self.model.last_res_block.register_forward_hook(_fwd_hook)
        try:
            with torch.enable_grad():
                img_req = img.detach().clone().requires_grad_(True)
                self.model.zero_grad(set_to_none=True)
                out = self.model(img_req, sen)
                cls_idx = (
                    int(torch.argmax(out.logits[0]).item())
                    if target_class is None
                    else int(target_class)
                )
                out.logits[0, cls_idx].backward()

            act = activations[0][0]
            grad = gradients[0][0]
            alpha = grad.mean(dim=(1, 2), keepdim=True)
            cam = F.relu((alpha * act).sum(dim=0, keepdim=True).unsqueeze(0))
            cam_up = F.interpolate(
                cam, size=(img.shape[2], img.shape[3]), mode="bilinear", align_corners=False
            )[0, 0]
            cam_np = cam_up.detach().cpu().numpy().astype(np.float32)

            wafer_mask = ((img[0, 0] + img[0, 1]) > 0).detach().cpu().numpy()
            if np.any(wafer_mask):
                cam_np = np.where(wafer_mask, cam_np, 0.0).astype(np.float32)

            c_max = float(cam_np.max())
            if c_max > 1e-8:
                cam_np = (cam_np / c_max).astype(np.float32)
            flat_idx = int(np.argmax(cam_np))
            peak_r, peak_c = divmod(flat_idx, cam_np.shape[1])
            return GradCAMResult(
                heatmap=cam_np, peak_rc=(int(peak_r), int(peak_c)), target_class=cls_idx
            )
        finally:
            handle.remove()
            self.model.zero_grad(set_to_none=True)
            if was_training:
                self.model.train()


def evaluate_gradcam_localization(
    model: WaferNetHybrid,
    images: torch.Tensor,
    sensors: torch.Tensor,
    labels: npt.NDArray[np.int64],
    none_class_idx: int = 6,
    max_samples: int = 100,
    dilation_px: int = 3,
    device: str = "cpu",
) -> dict[str, float]:
    """Measure % of defect wafers where Grad-CAM peak lies inside the failing-die region."""
    gcam = WaferGradCAM(model)
    chosen = np.where(labels != none_class_idx)[0][:max_samples]
    if len(chosen) == 0:
        return {"n_checked": 0.0, "localization_rate": 0.0}

    hits = 0
    for idx in chosen:
        x_i = images[int(idx)].to(device)
        s_i = sensors[int(idx)].to(device)
        res = gcam.generate(x_i, s_i, target_class=int(labels[int(idx)]))
        fail_mask = images[int(idx), 1].cpu().numpy() > 0.5
        if not np.any(fail_mask):
            continue
        dilated = binary_dilation(fail_mask, iterations=dilation_px)
        pr, pc = res.peak_rc
        if bool(dilated[pr, pc]):
            hits += 1

    return {"n_checked": float(len(chosen)), "localization_rate": round(hits / len(chosen), 4)}
