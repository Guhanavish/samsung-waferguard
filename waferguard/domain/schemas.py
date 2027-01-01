"""Strict Pydantic v2 domain models for 8D dossiers and SOP retrieval (Section 6.3)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ContainmentAction(BaseModel):
    """Recommended containment action (never executed without human approval)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    action_type: Literal[
        "HOLD_LOTS",
        "DRY_CLEAN",
        "WET_CLEAN",
        "INSPECT_FOCUS_RING",
        "INSPECT_SHOWERHEAD",
        "INSPECT_HOTPLATE",
        "INSPECT_CMP_PAD",
        "INSPECT_ROBOT",
        "SEASONING",
        "CALIBRATION",
        "PART_SWAP",
        "MONITOR",
        "ENGINEER_REVIEW",
    ]
    target_chamber: str
    rationale: str = Field(min_length=10, max_length=300)


class RootCause(BaseModel):
    """Named upstream process chamber with numeric evidence."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    chamber_id: str
    module: str
    confidence: float = Field(ge=0.0, le=1.0)
    evidence: str = Field(min_length=10, max_length=400)


class FalsifiedHypothesis(BaseModel):
    """Competing hypothesis refuted with numeric cohort telemetry evidence."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    chamber_id: str
    module: str
    evidence: str = Field(min_length=10, max_length=400)


class EightDDossier(BaseModel):
    """8D containment dossier with hard Downstream-Blame validator (PRD Section 6.3)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    case_id: str = Field(pattern=r"^EXC-\d{4}-\d{4}-\d{4}$")
    d2_problem: str = Field(min_length=40)
    d3_containment: list[ContainmentAction] = Field(min_length=1)
    d4_root_cause: RootCause
    falsified_hypotheses: list[FalsifiedHypothesis] = Field(min_length=1)
    d5_corrective: list[str]
    citations: list[str] = Field(min_length=1)
    status: Literal["PENDING_APPROVAL", "APPROVED", "REJECTED"] = "PENDING_APPROVAL"

    @field_validator("d4_root_cause")
    @classmethod
    def not_downstream(cls, v: RootCause) -> RootCause:
        """Enforce Downstream-Blame Gate: detection tools cannot be named root cause."""
        if v.module.upper() in {"INSP", "METRO", "TEST"}:
            raise ValueError("detection tool cannot be named as root cause")
        return v


class SOPChunk(BaseModel):
    """Retrieved SOP or 8D report section."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    doc_id: str
    section_id: str
    doc_type: Literal["SOP", "8D"]
    module: str
    text: str
    signatures: list[str] = Field(default_factory=list)
    sensors: list[str] = Field(default_factory=list)
    actions: list[str] = Field(default_factory=list)
    score: float = 0.0


class Message(BaseModel):
    """Chat message passed to ``LLMProvider``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    role: Literal["system", "user", "assistant", "tool"]
    content: str


class ToolSpec(BaseModel):
    """JSON-schema tool specification advertised to ``LLMProvider``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    description: str
    parameters: dict[str, Any]


class LLMResult(BaseModel):
    """Normalized LLM completion output."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    content: str
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    model: str = "local"
