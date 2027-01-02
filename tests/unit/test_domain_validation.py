"""Unit tests for domain schemas, Downstream-Blame validator, config YAML, and SOP corpus."""

from __future__ import annotations

import json
import unittest
from collections.abc import Sequence
from datetime import UTC, datetime

from pydantic import BaseModel

from pydantic import ValidationError

from waferguard.config import ROOT_DIR, get_settings, load_yaml_config
from waferguard.core.protocols import LLMProvider, ProviderFactory
from waferguard.domain.descriptors import RouteStep, WaferLotDescriptor
from waferguard.domain.schemas import (
    Message,
    ToolSpec,
    ContainmentAction,
    EightDDossier,
    FalsifiedHypothesis,
    LLMResult,
    RootCause,
)


class TestDomainSchemasAndSOPCorpus(unittest.TestCase):
    """Verify PRD Section 6.2-6.3 domain invariants and 100-doc SOP corpus."""

    def test_downstream_blame_validator_rejects_insp_metro_test(self) -> None:
        for bad_mod in ("INSP", "METRO", "TEST"):
            with self.assertRaises(ValidationError):
                EightDDossier(
                    case_id="EXC-2026-1207-0042",
                    d2_problem="Edge-Ring excursion on 9 of 25 wafers in LOT-46213 during sort.",
                    d3_containment=[
                        ContainmentAction(
                            action_type="HOLD_LOTS",
                            target_chamber="ETCH-07B",
                            rationale="Hold remaining lots pending focus-ring inspection.",
                        )
                    ],
                    d4_root_cause=RootCause(
                        chamber_id=f"{bad_mod}-11",
                        module=bad_mod,
                        confidence=0.9,
                        evidence="Detected at inspection.",
                    ),
                    falsified_hypotheses=[
                        FalsifiedHypothesis(
                            chamber_id="CVD-03A",
                            module="CVD",
                            evidence="Cohort edge-fail ratio 1.02x baseline.",
                        )
                    ],
                    d5_corrective=["Schedule dry clean"],
                    citations=["SOP-ETCH-114"],
                )

    def test_valid_dossier_and_slots_descriptor_and_factory(self) -> None:
        dossier = EightDDossier(
            case_id="EXC-2026-1207-0042",
            d2_problem="Edge-Ring excursion on 9 of 25 wafers in LOT-46213 during sort.",
            d3_containment=[
                ContainmentAction(
                    action_type="DRY_CLEAN",
                    target_chamber="ETCH-07B",
                    rationale="RF forward power CV reached 3.2 sigma at 410 RF hours.",
                )
            ],
            d4_root_cause=RootCause(
                chamber_id="ETCH-07B",
                module="ETCH",
                confidence=0.86,
                evidence="Cohort lift 4.1x and RF CV z=3.2.",
            ),
            falsified_hypotheses=[
                FalsifiedHypothesis(
                    chamber_id="CVD-03A",
                    module="CVD",
                    evidence="Cohort lift 1.02x; showerhead temp normal.",
                )
            ],
            d5_corrective=["Replace focus ring"],
            citations=["SOP-ETCH-114", "8D-2025-0317"],
        )
        self.assertEqual(dossier.status, "PENDING_APPROVAL")

        now = datetime.now(UTC)
        desc = WaferLotDescriptor(
            lot_id="LOT-46213",
            product="DRAM-A",
            wafer_rows=(0, 1, 2),
            route=(RouteStep(1, "ETCH_POLY", "ETCH", "ETCH-07B", now, now),),
            test_ts=now,
        )
        self.assertEqual(desc.lot_id, "LOT-46213")

        @ProviderFactory.register("dummy_test")
        class _DummyLLM(LLMProvider):
            async def complete(
                self,
                messages: Sequence[Message],
                tools: Sequence[ToolSpec],
                response_model: type[BaseModel] | None = None,
            ) -> LLMResult:
                return LLMResult(content="{}")

        s = get_settings().model_copy(update={"llm_provider": "dummy_test"})
        inst = ProviderFactory.create(s)
        self.assertIsInstance(inst, _DummyLLM)

    def test_configs_and_100_doc_sop_corpus_load_cleanly(self) -> None:
        smap = load_yaml_config(ROOT_DIR / "configs" / "sensor_map.yaml")
        self.assertGreaterEqual(len(smap["sensors"]), 14)

        sop_data = json.loads((ROOT_DIR / "data" / "sop" / "fab_8d_manuals.json").read_text())
        self.assertEqual(len(sop_data["documents"]), 100)
        doc_ids = {d["doc_id"] for d in sop_data["documents"]}
        self.assertIn("SOP-ETCH-114", doc_ids)
        self.assertIn("8D-2025-0317", doc_ids)


if __name__ == "__main__":
    unittest.main(verbosity=2)
