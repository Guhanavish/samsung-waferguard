"""Section-level chunker for data/sop/fab_8d_manuals.json (PRD Section 4.2 & Week 3 Mon)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal, cast

from waferguard.core.logging import get_logger
from waferguard.domain.schemas import SOPChunk

logger = get_logger(__name__)


def load_sop_chunks(sop_json_path: Path) -> list[SOPChunk]:
    """Parse ``fab_8d_manuals.json`` into section-level ``SOPChunk`` instances."""
    if not sop_json_path.exists():
        raise FileNotFoundError(f"SOP/8D corpus not found: {sop_json_path}")

    raw = json.loads(sop_json_path.read_text(encoding="utf-8"))
    docs = raw.get("documents", raw if isinstance(raw, list) else [])
    chunks: list[SOPChunk] = []

    for doc in docs:
        doc_id = str(doc["doc_id"])
        doc_type = cast(Literal["SOP", "8D"], str(doc.get("doc_type", "SOP")).upper())
        module = str(doc.get("module", "GENERAL")).upper()
        title = str(doc.get("title", ""))

        for sec in doc.get("sections", []):
            sec_id = str(sec.get("section_id", doc_id))
            body = str(sec.get("text", "")).strip()
            sigs = [str(s) for s in sec.get("signatures", [])]
            sens = [str(s) for s in sec.get("sensors", [])]
            acts = [str(a) for a in sec.get("actions", [])]
            chunks.append(
                SOPChunk(
                    doc_id=doc_id,
                    section_id=sec_id,
                    doc_type=doc_type,
                    module=module,
                    text=f"{sec_id} {title}: {body}".strip(),
                    signatures=sigs,
                    sensors=sens,
                    actions=acts,
                    score=0.0,
                )
            )

    logger.info("Loaded %d SOP/8D sections from %s", len(chunks), sop_json_path)
    return chunks
