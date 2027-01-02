"""Tamper-evident append-only SHA-256 HashChainAuditLog (PRD Sections 6.1 & 6.5)."""

from __future__ import annotations

import hashlib
import json
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

GENESIS_HASH = "0" * 64


def _canonical_json(payload: dict[str, Any]) -> str:
    """Serialize payload deterministically for reproducible SHA-256 hashing."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)


def compute_record_hash(prev_hash: str, payload: dict[str, Any]) -> str:
    """Compute ``SHA-256(prev_hash + canonical_json(payload))``."""
    raw = f"{prev_hash}{_canonical_json(payload)}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def digest_object(obj: Any) -> str:
    """Return short SHA-256 hex digest of an arbitrary output object."""
    raw = json.dumps(obj, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


class HashChainAuditLog:
    """Thread-safe append-only JSONL audit log with cryptographic hash-chain verification."""

    def __init__(self, log_path: Path | None = None) -> None:
        """Initialize audit log backed by memory and optional append-only JSONL file."""
        self.log_path = log_path
        self._lock = threading.Lock()
        self._records: list[dict[str, Any]] = []
        self._last_hash: str = GENESIS_HASH

        if self.log_path is not None and self.log_path.exists():
            lines = [
                ln
                for ln in self.log_path.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            for ln in lines:
                rec = json.loads(ln)
                self._records.append(rec)
                self._last_hash = str(rec["record_hash"])

    @property
    def last_hash(self) -> str:
        """Return the latest record hash (or genesis hash when empty)."""
        return self._last_hash

    @property
    def records(self) -> list[dict[str, Any]]:
        """Return shallow copy of in-memory audit records."""
        with self._lock:
            return list(self._records)

    def append(
        self,
        event: str,
        case_id: str,
        function: str,
        inputs: dict[str, Any],
        output_digest: str,
        duration_ms: float,
    ) -> dict[str, Any]:
        """Append one hash-chained audit entry and return the sealed record."""
        with self._lock:
            payload: dict[str, Any] = {
                "timestamp": datetime.now(UTC).isoformat(),
                "event": event,
                "case_id": case_id,
                "function": function,
                "inputs": inputs,
                "output_digest": output_digest,
                "duration_ms": round(float(duration_ms), 3),
                "prev_hash": self._last_hash,
            }
            rec_hash = compute_record_hash(self._last_hash, payload)
            record = {**payload, "record_hash": rec_hash}
            self._records.append(record)
            self._last_hash = rec_hash

            if self.log_path is not None:
                self.log_path.parent.mkdir(parents=True, exist_ok=True)
                with self.log_path.open("a", encoding="utf-8") as fh:
                    fh.write(_canonical_json(record) + "\n")

            return record

    def verify_chain(self) -> bool:
        """Re-read records and verify every ``prev_hash`` and ``record_hash`` link."""
        if self.log_path is not None and self.log_path.exists():
            lines = [
                ln
                for ln in self.log_path.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            try:
                records = [json.loads(ln) for ln in lines]
            except json.JSONDecodeError:
                return False
        else:
            records = self.records

        expected_prev = GENESIS_HASH
        for rec in records:
            if not isinstance(rec, dict) or "record_hash" not in rec or "prev_hash" not in rec:
                return False
            if str(rec["prev_hash"]) != expected_prev:
                return False
            stored_hash = str(rec["record_hash"])
            payload = {k: v for k, v in rec.items() if k != "record_hash"}
            if compute_record_hash(expected_prev, payload) != stored_hash:
                return False
            expected_prev = stored_hash
        return True
