"""Unit tests for @circuit_breaker, HashChainAuditLog tamper detection, @timed, and TaskGroup."""

from __future__ import annotations

import asyncio
import sys
import tempfile
import time
import unittest
from datetime import UTC, datetime
from pathlib import Path

from waferguard.core.audit import HashChainAuditLog
from waferguard.core.concurrency import investigate_cohorts
from waferguard.core.decorators import CircuitOpenError, circuit_breaker, immutable_audit_log, timed
from waferguard.domain.descriptors import CohortStats, Suspect, WaferLotDescriptor


class TestAuditCircuitAndConcurrency(unittest.TestCase):
    """Verify PRD Section 6.4-6.5 decorators, hash-chain tamper detection, and slots savings."""

    def test_circuit_breaker_transitions_closed_open_half_open_closed(self) -> None:
        calls = {"n": 0, "fail": True}

        @circuit_breaker(failure_threshold=3, recovery_s=0.05)
        async def flaky() -> str:
            calls["n"] += 1
            if calls["fail"]:
                raise ConnectionError("down")
            return "ok"

        brk = getattr(flaky, "breaker")
        self.assertEqual(brk.state, "CLOSED")
        for _ in range(3):
            with self.assertRaises(ConnectionError):
                asyncio.run(flaky())
        self.assertEqual(brk.state, "OPEN")

        with self.assertRaises(CircuitOpenError):
            asyncio.run(flaky())

        time.sleep(0.06)
        self.assertEqual(brk.state, "HALF_OPEN")
        calls["fail"] = False
        self.assertEqual(asyncio.run(flaky()), "ok")
        self.assertEqual(brk.state, "CLOSED")

    def test_hash_chain_audit_log_detects_tampered_line_and_timed_records(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            log_file = Path(td) / "audit.jsonl"
            audit = HashChainAuditLog(log_path=log_file)

            @immutable_audit_log(event="tool_call", audit_log=audit)
            @timed(budget_ms=500.0)
            def sample_tool(x: int, case_id: str = "EXC-2026-1207-0001") -> int:
                return x + 1

            self.assertEqual(sample_tool(10, case_id="EXC-2026-1207-0001"), 11)
            self.assertEqual(sample_tool(20, case_id="EXC-2026-1207-0002"), 21)
            self.assertTrue(audit.verify_chain())
            self.assertEqual(len(getattr(sample_tool, "latencies_ms")), 2)

            raw = log_file.read_text(encoding="utf-8")
            tampered = raw.replace("EXC-2026-1207-0001", "EXC-9999-9999-9999")
            self.assertNotEqual(tampered, raw)
            log_file.write_text(tampered, encoding="utf-8")
            self.assertFalse(audit.verify_chain())

    def test_investigate_cohorts_and_slots_descriptor_memory(self) -> None:
        class _DummyStore:
            async def cohort(
                self, chamber_id: str, center_ts: datetime, window: object
            ) -> CohortStats:
                return CohortStats(
                    chamber_id=chamber_id,
                    cohort_lots=5,
                    cohort_wafers=60,
                    signature_match_rate=0.4,
                    baseline_match_rate=0.1,
                    lift=4.0,
                    yield_delta_pts=-8.0,
                )

        now = datetime.now(UTC)
        suspects = [Suspect("ETCH-07B", "ETCH", now), Suspect("CVD-03A", "CVD", now)]
        res = asyncio.run(investigate_cohorts(_DummyStore(), suspects))
        self.assertEqual([r.chamber_id for r in res], ["ETCH-07B", "CVD-03A"])

        desc = WaferLotDescriptor("LOT-1", "DRAM-A", (0, 1), (), now)
        self.assertFalse(hasattr(desc, "__dict__"))
        self.assertLess(sys.getsizeof(desc), 120)


if __name__ == "__main__":
    unittest.main(verbosity=2)
