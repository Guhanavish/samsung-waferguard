"""Memory-efficient slots dataclasses for wafer lots, routes, and tool outputs (Section 6.3)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime


@dataclass(slots=True, frozen=True)
class RouteStep:
    """Single manufacturing step in a wafer lot's routing sequence."""

    step_seq: int
    step_name: str
    module: str
    chamber_id: str
    track_in_ts: datetime
    track_out_ts: datetime


@dataclass(slots=True, frozen=True)
class WaferLotDescriptor:
    """Immutable descriptor linking a lot to its memmap wafer rows and route (Section 6.3)."""

    lot_id: str
    product: str
    wafer_rows: tuple[int, ...]
    route: tuple[RouteStep, ...]
    test_ts: datetime


@dataclass(slots=True, frozen=True)
class NoveltyVerdict:
    """Autoencoder + Mahalanobis novelty score for a wafer."""

    recon_mse: float
    mahalanobis: float
    score: float
    is_novel: bool


@dataclass(slots=True, frozen=True)
class VisionSignature:
    """Per-wafer spatial defect prediction, polar descriptors, and Grad-CAM peak."""

    wafer_id: str
    predicted_class: str
    class_probs: dict[str, float]
    novelty: NoveltyVerdict
    radial_profile: tuple[float, ...]
    edge_ratio: float
    lineness: float
    gradcam_peak: tuple[int, int]
    severity_yield_loss_pct: float


@dataclass(slots=True, frozen=True)
class CohortStats:
    """Cohort telemetry and yield summary for one suspect chamber over +-window_h."""

    chamber_id: str
    cohort_lots: int
    cohort_wafers: int
    signature_match_rate: float
    baseline_match_rate: float
    lift: float
    yield_delta_pts: float
    sensor_drift: dict[str, dict[str, float]] = field(default_factory=dict)
    hours_since_wet_clean: float = 0.0
    skew_corrected_s: float = 0.0
    evidence_strength: str = "WEAK"


@dataclass(slots=True, frozen=True)
class Suspect:
    """Candidate upstream root-cause chamber to verify via cohort telemetry."""

    chamber_id: str
    module: str
    ts: datetime
    prior_score: float = 0.5
