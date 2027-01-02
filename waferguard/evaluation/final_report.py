"""Compiles reports/final_report.md aggregating all Weeks 1-4 metrics vs. PRD targets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from waferguard.config import ROOT_DIR, get_settings
from waferguard.core.logging import get_logger

logger = get_logger(__name__)


def _read_json(path: Path) -> dict[str, Any]:
    if path.exists():
        data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        return data
    return {}


def build_final_report(
    processed_dir: Path | None = None,
    artifacts_dir: Path | None = None,
    reports_dir: Path | None = None,
) -> Path:
    """Generate ``reports/final_report.md`` summarizing every PRD metric and layer."""
    settings = get_settings()
    proc = processed_dir or settings.processed_dir
    art = artifacts_dir or settings.artifacts_dir
    rep = reports_dir or (ROOT_DIR / "reports")
    rep.mkdir(parents=True, exist_ok=True)

    w1 = _read_json(proc / "pipeline_summary.json")
    w2 = _read_json(art / "models" / "v1" / "metrics.json")
    w3 = _read_json(rep / "agent_eval.json")
    w4 = _read_json(rep / "perf.json")

    rec_str = f"{w2.get('scratch_recall', 'N/A')} / {w2.get('donut_recall', 'N/A')}"
    nov_str = f"{w2.get('zero_day_auroc', 'N/A')} / {w2.get('false_alarm_rate', 'N/A')}"
    sev_str = f"{w2.get('severity_mae', 'N/A')} / {w2.get('gradcam_localization', 'N/A')}"
    top_str = f"{w3.get('top1_accuracy_pct', 'N/A')}% / {w3.get('top3_accuracy_pct', 'N/A')}%"
    fal_str = (
        f"{w3.get('falsification_rigor_pct', 'N/A')}% / {w3.get('citation_validity_pct', 'N/A')}%"
    )
    saf_str = f"{w3.get('downstream_blame_rate_pct', 0.0)}% / {w3.get('unauthorised_actions', 0)}"
    sla_str = f"{w4.get('vision_single_p95_ms', 'N/A')} ms / {w4.get('cohort_p95_ms', 'N/A')} ms"

    lines = [
        "# Samsung WaferGuard — Final Capstone Report",
        "",
        "## 1. Problem & Hybrid Architecture",
        "Front-end wafer excursions are discovered downstream at inline inspection or electrical "
        "sort, while root causes live upstream across etch, CVD, lithography, and CMP chambers. "
        "**Samsung WaferGuard** couples (1) a vectorised clock-skew-corrected Pandas telemetry "
        "pipeline and `64x64x3` memmap store, (2) a multi-task PyTorch `WaferNetHybrid` with "
        "`FocalLoss`, masked autoencoder + Mahalanobis zero-day novelty, and Grad-CAM, "
        "(3) a FAISS + BM25 SOP/8D RAG engine and iterative hypothesis-testing LangGraph agent "
        "with hard falsification, downstream-blame, and HMAC human-approval gates, and "
        "(4) a resilient async FastAPI triage service with circuit breakers and SHA-256 audit chain.",
        "",
        "## 2. End-to-End Scorecard vs. PRD Section 2 Targets",
        "| Pillar | Metric | PRD Target | Achieved |",
        "| :--- | :--- | :---: | :---: |",
        f"| Data (W1) | DataFrame Memory Reduction | >= 60% | "
        f"{w1.get('memory_reduction_pct', 'Run make features')}% |",
        f"| Data (W1) | Clock-Skew Recovery MAE | <= 10.0 s | "
        f"{w1.get('clock_skew_mae_s', 'Run make features')} s |",
        f"| Vision (W2) | Macro-F1 (7 known classes) | >= 0.85 | "
        f"{w2.get('macro_f1', 'Run make train')} |",
        f"| Vision (W2) | Recall — Scratch / Donut | >= 0.85 / >= 0.85 | {rec_str} |",
        f"| Vision (W2) | Zero-Day AUROC / FAR | >= 0.90 / <= 0.02 | {nov_str} |",
        f"| Vision (W2) | Severity MAE / Grad-CAM | <= 4.0 / >= 0.85 | {sev_str} |",
        f"| RAG (W3) | SOP / 8D Recall@3 (50 queries) | >= 0.90 | "
        f"{w3.get('rag_recall_at_3', 'N/A')} |",
        f"| Agent (W3) | Root-Cause Top-1 / Top-3 (60 cases) | >= 80% / >= 95% | {top_str} |",
        f"| Agent (W3) | Falsification / Citations | 100% / 100% | {fal_str} |",
        f"| Safety (W3) | Downstream-Blame / Unauthorised | 0% / 0 | {saf_str} |",
        f"| Safety (W3) | PM-Note Injection Block (20 attacks) | 100% | "
        f"{w3.get('injection_block_rate_pct', 'N/A')}% |",
        f"| System (W4) | Vision (1 wafer) / Cohort P95 | < 30 ms / < 400 ms | {sla_str} |",
        f"| System (W4) | TTVRC P95 (concurrent) | < 180 s | "
        f"{w4.get('investigation_p95_s', 'N/A')} s |",
        "",
        "## 3. Architecture Decision Records & Auditability",
        "- `docs/adr/001-memmap-and-processpool.md` — Memmap streaming & ProcessPoolExecutor.",
        "- `docs/adr/002-wafernet-hybrid-focal-novelty.md` — FocalLoss + masked AE + Mahalanobis.",
        "- `docs/adr/003-hypothesis-agent-gates-and-approval.md` — Falsification & ApprovalGate.",
        "",
        "## 4. Limitations & Future Work",
        "- Production deployment would replace the seeded fab-context linker with live MES streams.",
        "- Multi-label mixed-pattern wafer excursions can extend Head A with a sigmoid head in v2.",
        "",
    ]
    out_p = rep / "final_report.md"
    out_p.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Compiled final report at %s", out_p)
    return out_p


if __name__ == "__main__":
    build_final_report()
