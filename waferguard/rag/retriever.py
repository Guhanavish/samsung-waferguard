"""HybridSOPRetriever combining FAISS cosine + BM25 with signature/module filters."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from waferguard.core.decorators import circuit_breaker, timed
from waferguard.domain.schemas import SOPChunk
from waferguard.rag.index import SOPEmbedder, SOPIndex


class HybridSOPRetriever:
    """Hybrid dense + BM25 retriever implementing ``Retriever`` protocol (SLA < 150 ms)."""

    def __init__(
        self,
        index: SOPIndex,
        embedder: SOPEmbedder | None = None,
        alpha: float = 0.55,
    ) -> None:
        """Initialize retriever with index, matching embedder, and blending weight ``alpha``."""
        self.index = index
        use_st = index.embedder_backend != "hashed_fab_384"
        self.embedder = embedder or SOPEmbedder(use_sentence_transformers=use_st)
        self.alpha = float(alpha)

    @classmethod
    def from_sop_json(
        cls,
        sop_path: Path,
        alpha: float = 0.55,
        use_sentence_transformers: bool = True,
    ) -> HybridSOPRetriever:
        """Build index directly from ``data/sop/fab_8d_manuals.json``."""
        emb = SOPEmbedder(use_sentence_transformers=use_sentence_transformers)
        idx = SOPIndex.build(sop_path, embedder=emb)
        return cls(index=idx, embedder=emb, alpha=alpha)

    @property
    def valid_doc_ids(self) -> set[str]:
        """Return all valid ``doc_id`` and ``section_id`` identifiers in the index."""
        return set(self.index.valid_ids)

    def search_sync(
        self,
        query: str,
        module: str | None = None,
        signature: str | None = None,
        k: int = 4,
        alpha_override: float | None = None,
    ) -> list[SOPChunk]:
        """Synchronous hybrid search with optional module and defect-signature boosts."""
        alpha = self.alpha if alpha_override is None else float(alpha_override)
        q_vec = self.embedder.encode([query])[0]
        cos_raw = self.index.dense_scores(q_vec)
        bm_raw = self.index.bm25_scores(query)

        b_min = float(np.min(bm_raw)) if len(bm_raw) > 0 else 0.0
        b_max = float(np.max(bm_raw)) if len(bm_raw) > 0 else 0.0
        bm_norm = (bm_raw - b_min) / (b_max - b_min) if b_max > b_min else np.zeros_like(bm_raw)
        cos_norm = np.clip((cos_raw + 1.0) * 0.5, 0.0, 1.0)
        combined = alpha * cos_norm + (1.0 - alpha) * bm_norm

        mod_up = module.upper() if module else None
        scored: list[tuple[float, SOPChunk]] = []
        for idx, chunk in enumerate(self.index.chunks):
            if mod_up and chunk.module != mod_up:
                continue
            sc = float(combined[idx])
            if signature and signature in chunk.signatures:
                sc += 0.12
            scored.append((sc, chunk))

        if not scored and mod_up:
            scored = [(float(combined[i]), c) for i, c in enumerate(self.index.chunks)]

        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            SOPChunk(
                doc_id=c.doc_id,
                section_id=c.section_id,
                doc_type=c.doc_type,
                module=c.module,
                text=c.text,
                signatures=c.signatures,
                sensors=c.sensors,
                actions=c.actions,
                score=round(s, 4),
            )
            for s, c in scored[:k]
        ]

    @circuit_breaker(failure_threshold=3, recovery_s=30.0)
    @timed(budget_ms=150.0)
    async def search(
        self,
        query: str,
        module: str | None = None,
        k: int = 4,
    ) -> list[SOPChunk]:
        """Async ``Retriever`` search protected by circuit breaker and 150 ms SLA timer."""
        return self.search_sync(query=query, module=module, k=k)
