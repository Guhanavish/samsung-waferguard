"""Singleton AppContainer initialized once inside FastAPI lifespan (PRD Week 4 Wed)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from waferguard.agent.gates import ApprovalGate
from waferguard.agent.graph import InvestigationOutput, WaferGuardAgent
from waferguard.agent.providers.factory import ProviderFactory
from waferguard.agent.tools import FabTelemetryStore, WaferGuardToolset, WaferVisionEngine
from waferguard.config import Settings, get_settings
from waferguard.core.audit import HashChainAuditLog
from waferguard.core.protocols import LLMProvider
from waferguard.rag.index import SOPIndex
from waferguard.rag.retriever import HybridSOPRetriever


@dataclass
class AppContainer:
    """Runtime singletons held on ``app.state.container``."""

    settings: Settings
    vision_engine: WaferVisionEngine
    telemetry_store: FabTelemetryStore
    retriever: HybridSOPRetriever
    audit_log: HashChainAuditLog
    approval_gate: ApprovalGate
    toolset: WaferGuardToolset
    llm_provider: LLMProvider
    agent: WaferGuardAgent
    cases: dict[str, InvestigationOutput] = field(default_factory=dict)
    case_counter: int = 0

    def next_case_id(self) -> str:
        """Generate sequential ``EXC-2026-1207-XXXX`` identifier."""
        self.case_counter += 1
        return f"EXC-2026-1207-{self.case_counter:04d}"

    def breaker_states(self) -> dict[str, str]:
        """Expose live circuit-breaker states for ``GET /v1/health``."""
        states: dict[str, str] = {}
        for name, obj in (
            ("llm_provider", getattr(self.llm_provider.complete, "breaker", None)),
            ("telemetry_store", getattr(self.telemetry_store.cohort, "breaker", None)),
            ("sop_retriever", getattr(self.retriever.search, "breaker", None)),
        ):
            states[name] = str(obj.state) if obj is not None else "CLOSED"
        return states


def build_container(
    settings: Settings | None = None,
    processed_dir_override: Path | None = None,
    use_st: bool = False,
) -> AppContainer:
    """Construct vision engine, telemetry store, RAG index, audit chain, and agent."""
    cfg = settings or get_settings()
    proc_dir = processed_dir_override or cfg.processed_dir

    vision = WaferVisionEngine.from_artifacts(proc_dir, cfg.artifacts_dir / "models")
    if (proc_dir / "wafer_lots.parquet").exists() or (proc_dir / "wafer_lots.pkl").exists():
        store = FabTelemetryStore.from_processed_dir(proc_dir)
    else:
        import pandas as pd

        store = FabTelemetryStore(pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame())

    idx_dir = cfg.artifacts_dir / "index"
    if (idx_dir / "chunks.json").exists() and (idx_dir / "embeddings.npy").exists():
        retriever = HybridSOPRetriever(index=SOPIndex.load(idx_dir))
    else:
        retriever = HybridSOPRetriever.from_sop_json(
            cfg.sop_path, use_sentence_transformers=use_st
        )

    audit_log = HashChainAuditLog(log_path=cfg.artifacts_dir / "audit" / "audit_chain.jsonl")
    secret = os.getenv("WAFERGUARD_APPROVAL_SECRET", "waferguard-fab-approval-key-2026")
    approval_gate = ApprovalGate(secret_key=secret, audit_log=audit_log)

    toolset = WaferGuardToolset(
        vision_engine=vision,
        telemetry_store=store,
        retriever=retriever,
        audit_log=audit_log,
    )
    llm_provider = ProviderFactory.create(cfg)
    agent = WaferGuardAgent(toolset=toolset, llm_provider=llm_provider)

    return AppContainer(
        settings=cfg,
        vision_engine=vision,
        telemetry_store=store,
        retriever=retriever,
        audit_log=audit_log,
        approval_gate=approval_gate,
        toolset=toolset,
        llm_provider=llm_provider,
        agent=agent,
    )
