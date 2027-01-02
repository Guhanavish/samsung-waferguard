"""L2-normalised FAISS IndexFlatIP + BM25 index over fab SOP & 8D sections (Week 3 Mon)."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pickle
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from waferguard.config import get_settings
from waferguard.core.logging import get_logger
from waferguard.domain.schemas import SOPChunk
from waferguard.rag.chunker import load_sop_chunks

logger = get_logger(__name__)

TOKEN_RE = re.compile(r"[a-z0-9_.\-]+")


def l2_normalize(mat: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """L2-normalise vectors along last axis safely."""
    arr = np.asarray(mat, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return (arr / np.where(norms > 1e-12, norms, 1.0)).astype(np.float32)


def tokenize_fab(text: str) -> list[str]:
    """Tokenize semiconductor SOP text preserving sensor tags, doc IDs, and signatures."""
    raw = TOKEN_RE.findall(text.lower())
    out: list[str] = []
    for tok in raw:
        out.append(tok)
        if "_" in tok or "-" in tok or "." in tok:
            out.extend([p for p in re.split(r"[_\-.]+", tok) if p])
    return out


class SimpleBM25:
    """Pure-Python BM25Okapi fallback matching ``rank_bm25.BM25Okapi``."""

    def __init__(self, corpus_tokens: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        """Pre-compute IDF and document term frequencies."""
        self.k1 = k1
        self.b = b
        self.doc_freqs: list[Counter[str]] = [Counter(doc) for doc in corpus_tokens]
        self.doc_lens = [len(doc) for doc in corpus_tokens]
        self.avgdl = sum(self.doc_lens) / max(len(self.doc_lens), 1)
        self.n_docs = len(corpus_tokens)

        df_map: Counter[str] = Counter()
        for doc in self.doc_freqs:
            for term in doc:
                df_map[term] += 1
        self.idf = {
            term: math.log((self.n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
            for term, freq in df_map.items()
        }

    def get_scores(self, query_tokens: list[str]) -> npt.NDArray[np.float64]:
        """Score every document against ``query_tokens``."""
        scores = np.zeros(self.n_docs, dtype=np.float64)
        for idx, freqs in enumerate(self.doc_freqs):
            dl = self.doc_lens[idx]
            norm_len = self.k1 * (1.0 - self.b + self.b * dl / max(self.avgdl, 1e-6))
            s = 0.0
            for tok in query_tokens:
                tf = freqs.get(tok, 0)
                if tf > 0:
                    s += self.idf.get(tok, 0.0) * (tf * (self.k1 + 1.0)) / (tf + norm_len)
            scores[idx] = s
        return scores


class SOPEmbedder:
    """Encodes SOP/8D sections into L2-normalised 384-d vectors (MiniLM or offline hash)."""

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        dim: int = 384,
        use_sentence_transformers: bool = True,
    ) -> None:
        """Initialize embedder with optional SentenceTransformers backend."""
        self.model_name = model_name
        self.dim = dim
        self.backend = "hashed_fab_384"
        self._encoder: Any = None

        if use_sentence_transformers:
            try:
                from sentence_transformers import SentenceTransformer

                self._encoder = SentenceTransformer(model_name)
                self.backend = model_name
            except Exception as exc:
                logger.warning("SentenceTransformer unavailable (%s); using offline hash", exc)

    def encode(self, texts: list[str]) -> npt.NDArray[np.float32]:
        """Encode ``texts`` into L2-normalised float32 matrix ``[N, dim]``."""
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        if self._encoder is not None:
            vecs = self._encoder.encode(
                texts,
                batch_size=64,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )
            return l2_normalize(np.asarray(vecs, dtype=np.float32))

        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, txt in enumerate(texts):
            toks = tokenize_fab(txt)
            feats = [(t, 2.0) for t in toks] + [
                (f"{toks[j]}_{toks[j + 1]}", 1.0) for j in range(len(toks) - 1)
            ]
            vec = out[i]
            for f_str, w in feats:
                val = int.from_bytes(
                    hashlib.blake2b(f_str.encode("utf-8"), digest_size=8).digest(), "little"
                )
                vec[val % self.dim] += (1.0 if ((val >> 16) & 1) == 0 else -1.0) * w
        return l2_normalize(out)


class SOPIndex:
    """Stores FAISS ``IndexFlatIP`` (or NumPy fallback), BM25, and ``SOPChunk`` metadata."""

    def __init__(
        self,
        chunks: list[SOPChunk],
        embeddings: npt.NDArray[np.float32],
        bm25: Any,
        faiss_index: Any | None = None,
        embedder_backend: str = "hashed_fab_384",
    ) -> None:
        """Initialize searchable SOP index."""
        self.chunks = chunks
        self.embeddings = l2_normalize(embeddings)
        self.bm25 = bm25
        self.faiss_index = faiss_index
        self.embedder_backend = embedder_backend
        self.valid_ids: set[str] = {c.doc_id for c in chunks} | {c.section_id for c in chunks}

    @classmethod
    def build(
        cls,
        sop_json_path: Path,
        embedder: SOPEmbedder | None = None,
        use_sentence_transformers: bool = True,
    ) -> SOPIndex:
        """Build FAISS IndexFlatIP + BM25 index from ``fab_8d_manuals.json``."""
        chunks = load_sop_chunks(sop_json_path)
        emb = embedder or SOPEmbedder(use_sentence_transformers=use_sentence_transformers)
        texts = [
            f"{c.text} {' '.join(c.signatures)} {' '.join(c.sensors)} {' '.join(c.actions)}"
            for c in chunks
        ]
        vectors = l2_normalize(emb.encode(texts))
        tokenized = [tokenize_fab(t) for t in texts]

        bm25_obj: Any
        try:
            from rank_bm25 import BM25Okapi

            bm25_obj = BM25Okapi(tokenized)
        except ImportError:
            bm25_obj = SimpleBM25(tokenized)

        faiss_idx: Any = None
        try:
            import faiss

            faiss_idx = faiss.IndexFlatIP(int(vectors.shape[1]))
            faiss_idx.add(np.ascontiguousarray(vectors, dtype=np.float32))
        except ImportError:
            pass

        return cls(
            chunks=chunks,
            embeddings=vectors,
            bm25=bm25_obj,
            faiss_index=faiss_idx,
            embedder_backend=emb.backend,
        )

    def dense_scores(self, query_vec: npt.NDArray[np.float32]) -> npt.NDArray[np.float64]:
        """Exact cosine similarity via inner product on unit-norm vectors."""
        q = l2_normalize(query_vec).reshape(1, -1)
        if self.faiss_index is not None:
            k = len(self.chunks)
            dists, idxs = self.faiss_index.search(np.ascontiguousarray(q, dtype=np.float32), k)
            out = np.zeros(k, dtype=np.float64)
            for pos, sc in zip(idxs[0], dists[0], strict=True):
                if 0 <= int(pos) < k:
                    out[int(pos)] = float(sc)
            return out
        return (self.embeddings @ q[0]).astype(np.float64)

    def bm25_scores(self, query: str) -> npt.NDArray[np.float64]:
        """BM25 lexical relevance scores across all sections."""
        return np.asarray(self.bm25.get_scores(tokenize_fab(query)), dtype=np.float64)

    def save(self, index_dir: Path) -> Path:
        """Persist ``faiss.index``, ``bm25.pkl``, ``embeddings.npy``, and ``chunks.json``."""
        index_dir.mkdir(parents=True, exist_ok=True)
        np.save(index_dir / "embeddings.npy", self.embeddings)
        if self.faiss_index is not None:
            try:
                import faiss

                faiss.write_index(self.faiss_index, str(index_dir / "faiss.index"))
            except Exception as exc:
                logger.warning("Failed saving faiss.index: %s", exc)
        else:
            (index_dir / "faiss.index").write_bytes(self.embeddings.tobytes())

        with (index_dir / "bm25.pkl").open("wb") as fh:
            pickle.dump(self.bm25, fh, protocol=pickle.HIGHEST_PROTOCOL)

        (index_dir / "chunks.json").write_text(
            json.dumps([c.model_dump() for c in self.chunks], indent=2) + "\n", encoding="utf-8"
        )
        (index_dir / "index_meta.json").write_text(
            json.dumps(
                {
                    "num_sections": len(self.chunks),
                    "dim": int(self.embeddings.shape[1]),
                    "embedder_backend": self.embedder_backend,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        logger.info("Saved SOP/8D RAG index (%d sections) to %s", len(self.chunks), index_dir)
        return index_dir

    @classmethod
    def load(cls, index_dir: Path) -> SOPIndex:
        """Load persisted SOP/8D index artifacts."""
        chunks = [
            SOPChunk.model_validate(item)
            for item in json.loads((index_dir / "chunks.json").read_text(encoding="utf-8"))
        ]
        embeddings = np.load(index_dir / "embeddings.npy").astype(np.float32)
        with (index_dir / "bm25.pkl").open("rb") as fh:
            bm25_obj = pickle.load(fh)

        faiss_idx: Any = None
        if (index_dir / "faiss.index").exists():
            try:
                import faiss

                faiss_idx = faiss.read_index(str(index_dir / "faiss.index"))
            except Exception:
                faiss_idx = None

        meta = json.loads((index_dir / "index_meta.json").read_text(encoding="utf-8"))
        return cls(
            chunks=chunks,
            embeddings=embeddings,
            bm25=bm25_obj,
            faiss_index=faiss_idx,
            embedder_backend=str(meta.get("embedder_backend", "hashed_fab_384")),
        )


def main() -> None:
    """CLI entrypoint for ``python -m waferguard.rag.index``."""
    parser = argparse.ArgumentParser(description="Build WaferGuard SOP/8D RAG Index.")
    parser.add_argument("--no-st", action="store_true", help="Use offline 384-d embedder")
    args = parser.parse_args()
    settings = get_settings()
    idx = SOPIndex.build(settings.sop_path, use_sentence_transformers=not args.no_st)
    idx.save(settings.artifacts_dir / "index")


if __name__ == "__main__":
    main()
