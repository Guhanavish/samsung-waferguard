"""Strict Pydantic v2 API request/response schemas (PRD Section 3.4)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ExcursionCreateRequest(BaseModel):
    """Request body for ``POST /v1/excursions``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    lot_id: str = Field(min_length=3, max_length=64)
    wafer_ids: list[str] = Field(min_length=1, max_length=256)
    detected_at_tool: str = Field(min_length=2, max_length=32)
    detected_ts: str


class ExcursionCreateResponse(BaseModel):
    """202 Accepted response for ``POST /v1/excursions``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    case_id: str
    status: str
    stream_url: str


class ExcursionDetailResponse(BaseModel):
    """Completed excursion dossier payload for ``GET /v1/excursions/{id}``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    case_id: str
    status: str
    signature: dict[str, Any]
    root_cause: dict[str, Any]
    falsified: list[dict[str, Any]]
    citations: list[str]
    recommended_actions: list[str]
    requires_human_approval: bool = True
    audit_hash: str
    time_to_triage_s: float


class ApprovalRequest(BaseModel):
    """Human engineer approval/rejection request for ``POST /v1/dossiers/{id}/approve``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    engineer_id: str = Field(min_length=3, max_length=64)
    approval_token: str = Field(min_length=16, max_length=128)
    decision: Literal["APPROVED", "REJECTED"] = "APPROVED"


class ApprovalResponse(BaseModel):
    """Sealed human approval response."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    case_id: str
    status: Literal["APPROVED", "REJECTED"]
    engineer_id: str
    executed_actions: list[dict[str, Any]]
    audit_hash: str


class HealthResponse(BaseModel):
    """Service readiness exposing circuit-breaker states and audit chain integrity."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    status: Literal["ok", "degraded"]
    model_version: str
    sop_sections_loaded: int
    audit_chain_valid: bool
    breakers: dict[str, str]
