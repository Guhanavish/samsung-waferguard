"""Versioned ModelRegistry for WaferNetHybrid checkpoints, standardizer, and novelty thresholds."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from waferguard.core.logging import get_logger
from waferguard.models.dataset import SensorStandardizer
from waferguard.models.network import WaferNetHybrid
from waferguard.models.novelty import NoveltyDetector

logger = get_logger(__name__)


@dataclass(frozen=True)
class LoadedWaferBundle:
    """Restored production vision bundle from ``ModelRegistry.load()``."""

    version: str
    model: WaferNetHybrid
    standardizer: SensorStandardizer
    novelty: NoveltyDetector
    metrics: dict[str, Any]
    config: dict[str, Any]


class ModelRegistry:
    """Manages versioned model directories ``artifacts/models/v{n}/`` and promotion pointer."""

    def __init__(self, models_dir: str | Path) -> None:
        """Initialize registry rooted at ``models_dir``."""
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.promoted_file = self.models_dir / "promoted.json"

    def save_version(
        self,
        version: str,
        model: WaferNetHybrid,
        standardizer: SensorStandardizer,
        novelty: NoveltyDetector,
        metrics: dict[str, Any],
        promote: bool = True,
    ) -> Path:
        """Save weights, config, metrics, standardizer, and novelty detector under ``v{n}``."""
        v_dir = self.models_dir / version
        v_dir.mkdir(parents=True, exist_ok=True)

        torch.save(model.state_dict(), v_dir / "model.pt")
        (v_dir / "config.json").write_text(
            json.dumps(model.get_config(), indent=2) + "\n", encoding="utf-8"
        )
        (v_dir / "metrics.json").write_text(
            json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
        )
        (v_dir / "standardizer.json").write_text(
            json.dumps(standardizer.to_dict(), indent=2) + "\n", encoding="utf-8"
        )
        novelty.save(v_dir)

        if promote:
            promo = {
                "promoted_version": version,
                "promoted_at": datetime.now(UTC).isoformat(),
                "metrics_summary": metrics,
            }
            self.promoted_file.write_text(json.dumps(promo, indent=2) + "\n", encoding="utf-8")
        logger.info("Saved WaferNetHybrid %s to %s (promoted=%s)", version, v_dir, promote)
        return v_dir

    def get_promoted_version(self) -> str:
        """Read currently promoted version string from ``promoted.json``."""
        if not self.promoted_file.exists():
            raise FileNotFoundError(f"No promoted.json in {self.models_dir}")
        payload = json.loads(self.promoted_file.read_text(encoding="utf-8"))
        return str(payload["promoted_version"])

    def load(self, version: str | None = None, device: str = "cpu") -> LoadedWaferBundle:
        """Load a specific or currently promoted ``LoadedWaferBundle``."""
        ver = version if version is not None else self.get_promoted_version()
        v_dir = self.models_dir / ver
        cfg = json.loads((v_dir / "config.json").read_text(encoding="utf-8"))
        metrics = json.loads((v_dir / "metrics.json").read_text(encoding="utf-8"))
        std = SensorStandardizer.from_dict(
            json.loads((v_dir / "standardizer.json").read_text(encoding="utf-8"))
        )
        novelty = NoveltyDetector.load(v_dir)

        model = WaferNetHybrid(
            in_channels=int(cfg["in_channels"]),
            num_classes=int(cfg["num_classes"]),
            sensor_dim=int(cfg["sensor_dim"]),
            use_attention=bool(cfg["use_attention"]),
            use_sensor_fusion=bool(cfg["use_sensor_fusion"]),
            dropout=float(cfg.get("dropout", 0.2)),
        )
        state = torch.load(v_dir / "model.pt", map_location=device, weights_only=True)
        model.load_state_dict(state)
        model.to(device)
        model.eval()
        return LoadedWaferBundle(
            version=ver,
            model=model,
            standardizer=std,
            novelty=novelty,
            metrics=metrics,
            config=cfg,
        )
