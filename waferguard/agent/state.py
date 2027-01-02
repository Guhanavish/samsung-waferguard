"""InvestigationState TypedDict for the LangGraph hypothesis-testing loop (Section 6.1)."""

from __future__ import annotations

from typing import Any, TypedDict

from waferguard.domain.descriptors import CohortStats, Suspect, VisionSignature
from waferguard.domain.schemas import EightDDossier, SOPChunk


class InvestigationState(TypedDict, total=False):
    """Mutable state passed across OBSERVE -> HYPOTHESISE -> VERIFY -> RE-EVALUATE -> DRAFT."""

    case_id: str
    lot_id: str
    wafer_ids: list[str]
    detected_at_tool: str
    detected_ts: str
    vision_signatures: list[VisionSignature]
    dominant_class: str
    dominant_prob: float
    is_novel: bool
    novelty_score: float
    radial_edge_ratio: float
    gradcam_peak: tuple[int, int]
    suspects: list[Suspect]
    tested_chambers: list[str]
    cohort_results: list[CohortStats]
    ranked_hypotheses: list[dict[str, Any]]
    falsified: list[dict[str, Any]]
    retrieved_sops: list[SOPChunk]
    technician_notes: list[str]
    injection_flags: list[str]
    loop_count: int
    max_loops: int
    degraded: bool
    dossier: EightDDossier | None
    audit_hash: str
    tool_calls: list[dict[str, Any]]
