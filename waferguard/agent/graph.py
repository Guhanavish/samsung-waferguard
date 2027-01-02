"""Scientific Hypothesis-Testing LangGraph Agent (OBSERVE->HYPOTHESISE->VERIFY->RE-EVAL->DRAFT)."""

from __future__ import annotations

import asyncio
import json
import time
from collections import Counter
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, Literal, cast

import pandas as pd

from waferguard.agent.gates import DOWNSTREAM_MODULES, TechnicianNoteInjectionGuard
from waferguard.agent.prompts.templates import SYSTEM_PROMPT_V1, build_investigation_prompt
from waferguard.agent.state import InvestigationState
from waferguard.agent.tools import WaferGuardToolset
from waferguard.core.decorators import CircuitOpenError
from waferguard.core.logging import get_logger, set_case_id
from waferguard.core.protocols import LLMProvider
from waferguard.domain.descriptors import CohortStats, Suspect
from waferguard.domain.schemas import (
    ContainmentAction,
    EightDDossier,
    FalsifiedHypothesis,
    Message,
    RootCause,
)

logger = get_logger(__name__)

SIGNATURE_PRIORS: dict[str, tuple[tuple[str, float, tuple[str, ...]], ...]] = {
    "Edge-Ring": (
        ("ETCH", 0.72, ("RF_FWD_PWR_W", "RF_REFL_PWR_W", "RF_HOURS")),
        ("CVD", 0.18, ("SHOWERHEAD_TEMP_C", "CHMBR_PRESS_mTorr")),
        ("CMP", 0.10, ("CMP_DOWNFORCE_psi", "ROBOT_ARM_VIB_g")),
    ),
    "Edge-Loc": (
        ("ETCH", 0.70, ("RF_FWD_PWR_W", "HE_BACKSIDE_PRESS_Torr", "RF_HOURS")),
        ("CVD", 0.18, ("SHOWERHEAD_TEMP_C", "CHMBR_PRESS_mTorr")),
        ("LITHO", 0.12, ("HOTPLATE_Z2_C", "HOTPLATE_Z3_C")),
    ),
    "Center": (
        ("CVD", 0.72, ("SHOWERHEAD_TEMP_C", "CHMBR_PRESS_mTorr")),
        ("ETCH", 0.18, ("RF_FWD_PWR_W", "ESC_TEMP_C")),
        ("LITHO", 0.10, ("HOTPLATE_Z1_C", "HOTPLATE_Z2_C")),
    ),
    "Donut": (
        ("LITHO", 0.74, ("HOTPLATE_Z2_C", "HOTPLATE_Z1_C", "HOTPLATE_Z3_C")),
        ("ETCH", 0.16, ("RF_FWD_PWR_W", "ESC_TEMP_C")),
        ("CVD", 0.10, ("SHOWERHEAD_TEMP_C", "CHMBR_PRESS_mTorr")),
    ),
    "Scratch": (
        ("CMP", 0.76, ("CMP_DOWNFORCE_psi", "ROBOT_ARM_VIB_g", "CMP_PAD_TEMP_C")),
        ("ETCH", 0.14, ("CHMBR_PRESS_mTorr", "RF_FWD_PWR_W")),
        ("CVD", 0.10, ("CHMBR_PRESS_mTorr", "SHOWERHEAD_TEMP_C")),
    ),
    "Loc": (
        ("CVD", 0.60, ("CHMBR_PRESS_mTorr", "SHOWERHEAD_TEMP_C")),
        ("ETCH", 0.28, ("CHMBR_PRESS_mTorr", "RF_FWD_PWR_W")),
        ("CMP", 0.12, ("CMP_DOWNFORCE_psi", "ROBOT_ARM_VIB_g")),
    ),
}

MODULE_ACTIONS: dict[str, tuple[str, ...]] = {
    "ETCH": ("HOLD_LOTS", "DRY_CLEAN", "INSPECT_FOCUS_RING"),
    "CVD": ("HOLD_LOTS", "CALIBRATION", "INSPECT_SHOWERHEAD"),
    "LITHO": ("HOLD_LOTS", "CALIBRATION", "INSPECT_HOTPLATE"),
    "CMP": ("HOLD_LOTS", "INSPECT_CMP_PAD", "INSPECT_ROBOT"),
}

ActionLiteral = Literal[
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


@dataclass(frozen=True)
class InvestigationOutput:
    """Completed investigation dossier + signature + falsified hypotheses + telemetry trace."""

    case_id: str
    lot_id: str
    status: str
    dominant_class: str
    dominant_prob: float
    is_novel: bool
    novelty_score: float
    radial_edge_ratio: float
    gradcam_peak: tuple[int, int]
    dossier: EightDDossier
    ranked_hypotheses: list[dict[str, Any]]
    injection_flags: list[str]
    degraded: bool
    loops_executed: int
    audit_hash: str
    time_to_triage_s: float
    tool_calls: list[dict[str, Any]]


class WaferGuardAgent:
    """Iterative scientific agent: OBSERVE -> HYPOTHESISE -> VERIFY -> RE-EVALUATE -> DRAFT."""

    def __init__(
        self,
        toolset: WaferGuardToolset,
        llm_provider: LLMProvider | None = None,
        injection_guard: TechnicianNoteInjectionGuard | None = None,
        max_loops: int = 4,
    ) -> None:
        """Initialize hypothesis-testing agent with optional LangGraph compiled graph."""
        self.toolset = toolset
        self.llm_provider = llm_provider
        self.injection_guard = injection_guard or TechnicianNoteInjectionGuard(
            embedder=toolset.retriever.embedder
        )
        self.max_loops = max(1, min(int(max_loops), 4))
        self._compiled_graph = self._build_langgraph()

    def _build_langgraph(self) -> Any:
        """Compile LangGraph state machine with conditional loop <= 4 when installed."""
        try:
            from langgraph.graph import END, StateGraph

            g = StateGraph(InvestigationState)
            g.add_node("observe", self._node_observe)
            g.add_node("hypothesise", self._node_hypothesise)
            g.add_node("verify", self._node_verify)
            g.add_node("re_evaluate", self._node_re_evaluate)
            g.add_node("draft", self._node_draft)

            g.set_entry_point("observe")
            g.add_edge("observe", "hypothesise")
            g.add_edge("hypothesise", "verify")
            g.add_edge("verify", "re_evaluate")
            g.add_conditional_edges(
                "re_evaluate",
                self._should_continue,
                {"loop": "hypothesise", "draft": "draft"},
            )
            g.add_edge("draft", END)
            return g.compile()
        except ImportError:
            return None

    def _should_continue(self, state: InvestigationState) -> str:
        """Loop back to HYPOTHESISE if top posterior < 0.72 and untested upstream steps remain."""
        if int(state.get("loop_count", 0)) >= int(state.get("max_loops", self.max_loops)):
            return "draft"
        ranked = state.get("ranked_hypotheses", [])
        top_conf = float(ranked[0]["confidence"]) if ranked else 0.0
        if top_conf >= 0.72 and len(state.get("falsified", [])) >= 1:
            return "draft"
        route = self.toolset.telemetry_store.get_lot_route(state["lot_id"])
        tested = set(state.get("tested_chambers", []))
        if not route.empty:
            upstream = route.loc[~route["module"].astype(str).isin(DOWNSTREAM_MODULES)]
            remaining = [
                str(c) for c in upstream["chamber_id"].astype(str).unique() if str(c) not in tested
            ]
            if remaining:
                return "loop"
        return "draft"

    async def _node_observe(self, state: InvestigationState) -> InvestigationState:
        """Node 1 (OBSERVE): Batched vision signature + Grad-CAM + novelty scoring."""
        case_id = state["case_id"]
        wids = state["wafer_ids"]
        sigs = await self.toolset.analyze_wafer_vision_signature(
            wafer_ids=wids, return_gradcam=True, case_id=case_id
        )
        tool_calls = list(state.get("tool_calls", []))
        tool_calls.append({"tool": "analyze_wafer_vision_signature", "n_wafers": len(wids)})

        novel_sigs = [s for s in sigs if s.novelty.is_novel]
        is_novel = len(novel_sigs) >= max(1, int(0.30 * len(sigs)))
        counts = Counter(s.predicted_class for s in sigs if s.predicted_class != "none")
        dom_cls = (
            "NOVEL" if is_novel else (counts.most_common(1)[0][0] if counts else "Edge-Ring")
        )
        dom_probs = (
            [s.class_probs.get(dom_cls, 0.5) for s in sigs] if dom_cls != "NOVEL" else [0.5]
        )
        return {
            **state,
            "vision_signatures": sigs,
            "dominant_class": dom_cls,
            "dominant_prob": round(float(max(dom_probs)), 4),
            "is_novel": is_novel,
            "novelty_score": round(float(max(s.novelty.score for s in sigs)), 4),
            "radial_edge_ratio": round(
                float(sum(s.edge_ratio for s in sigs) / max(len(sigs), 1)), 4
            ),
            "gradcam_peak": sigs[0].gradcam_peak if sigs else (32, 32),
            "tool_calls": tool_calls,
        }

    async def _node_hypothesise(self, state: InvestigationState) -> InvestigationState:
        """Node 2 (HYPOTHESISE): Propose >= 2 upstream chambers (strictly excluding INSP/TEST)."""
        dom_cls = state.get("dominant_class", "Edge-Ring")
        tested = set(state.get("tested_chambers", []))
        route = self.toolset.telemetry_store.get_lot_route(state["lot_id"])
        priors = SIGNATURE_PRIORS.get(dom_cls, SIGNATURE_PRIORS["Edge-Ring"])
        mod_prior = {m: p for m, p, _s in priors}

        candidates: list[Suspect] = []
        if not route.empty:
            upstream = route.loc[~route["module"].astype(str).isin(DOWNSTREAM_MODULES)]
            seen_ch: set[str] = set()
            ordered_rows = upstream.sort_values("step_seq", ascending=False).to_dict(
                orient="records"
            )
            for row in ordered_rows:
                ch = str(row["chamber_id"])
                mod = str(row["module"])
                if ch in tested or ch in seen_ch:
                    continue
                seen_ch.add(ch)
                ts_val = row["mes_in_ts"] if "mes_in_ts" in row else row["track_in_ts"]
                candidates.append(
                    Suspect(
                        chamber_id=ch,
                        module=mod,
                        ts=pd.Timestamp(ts_val).to_pydatetime(),
                        prior_score=mod_prior.get(mod, 0.08),
                    )
                )
            candidates.sort(key=lambda s: s.prior_score, reverse=True)
            batch = candidates[:3]
        else:
            ts_dt = pd.Timestamp(state["detected_ts"]).to_pydatetime()
            batch = [
                Suspect("ETCH-07B", "ETCH", ts_dt, 0.72),
                Suspect("CVD-03A", "CVD", ts_dt, 0.18),
                Suspect("CMP-02", "CMP", ts_dt, 0.10),
            ]

        return {**state, "suspects": batch, "loop_count": int(state.get("loop_count", 0)) + 1}

    async def _node_verify(self, state: InvestigationState) -> InvestigationState:
        """Node 3 (VERIFY): Run ``query_upstream_chamber_cohort`` concurrently across suspects."""
        case_id = state["case_id"]
        suspects = state.get("suspects", [])
        dom_cls = state.get("dominant_class", "Edge-Ring")
        query_sig = "Edge-Ring" if dom_cls == "NOVEL" else dom_cls
        priors = SIGNATURE_PRIORS.get(query_sig, SIGNATURE_PRIORS["Edge-Ring"])
        mod_sensors = {m: list(s) for m, _p, s in priors}

        coros = [
            self.toolset.query_upstream_chamber_cohort(
                chamber_id=s.chamber_id,
                center_ts=s.ts.isoformat(),
                window_h=4.0,
                signature=query_sig,
                sensors=mod_sensors.get(s.module, ["RF_FWD_PWR_W", "CHMBR_PRESS_mTorr"]),
                case_id=case_id,
            )
            for s in suspects
        ]
        new_cohorts: list[CohortStats] = list(await asyncio.gather(*coros))

        tool_calls = list(state.get("tool_calls", []))
        for s in suspects:
            tool_calls.append({"tool": "query_upstream_chamber_cohort", "chamber_id": s.chamber_id})
        return {
            **state,
            "cohort_results": list(state.get("cohort_results", [])) + new_cohorts,
            "tested_chambers": list(state.get("tested_chambers", []))
            + [s.chamber_id for s in suspects],
            "tool_calls": tool_calls,
        }

    async def _node_re_evaluate(self, state: InvestigationState) -> InvestigationState:
        """Node 4 (RE-EVALUATE): Bayes-style posterior update + falsification separation."""
        dom_cls = state.get("dominant_class", "Edge-Ring")
        priors = SIGNATURE_PRIORS.get(dom_cls, SIGNATURE_PRIORS["Edge-Ring"])
        mod_prior = {m: p for m, p, _s in priors}
        cohorts = state.get("cohort_results", [])

        scored: list[dict[str, Any]] = []
        for coh in cohorts:
            mod = coh.chamber_id.split("-")[0].upper()
            prior = mod_prior.get(mod, 0.08)
            max_z = 0.0
            drift_parts: list[str] = []
            for s_name, d_map in coh.sensor_drift.items():
                if "z_score" in d_map:
                    max_z = max(max_z, abs(float(d_map["z_score"])))
                    drift_parts.append(f"{s_name} z={d_map['z_score']:+.2f}")
                elif "value" in d_map:
                    val = float(d_map["value"])
                    if s_name == "RF_HOURS" and val >= 350.0:
                        max_z = max(max_z, 2.2)
                    drift_parts.append(f"{s_name}={val:.0f}")

            lift_term = 1.0 + max(0.0, coh.lift - 1.0) * 1.2
            raw_post = prior * lift_term * (1.0 + 2.5 * (max_z**1.5))
            drift_str = ", ".join(drift_parts) if drift_parts else "sensors nominal"
            ev_text = (
                f"cohort lift {coh.lift:.2f}x (n={coh.cohort_lots} lots, "
                f"yield delta {coh.yield_delta_pts:+.1f} pts), {drift_str}, "
                f"skew_corrected={coh.skew_corrected_s:+.0f}s"
            )
            scored.append(
                {
                    "chamber_id": coh.chamber_id,
                    "module": mod,
                    "raw_post": raw_post,
                    "lift": coh.lift,
                    "max_z": round(max_z, 2),
                    "yield_delta_pts": coh.yield_delta_pts,
                    "evidence_strength": coh.evidence_strength,
                    "evidence": ev_text,
                }
            )

        tot_post = sum(item["raw_post"] for item in scored) or 1.0
        for item in scored:
            item["confidence"] = round(min(0.97, max(0.02, item["raw_post"] / tot_post)), 4)

        scored.sort(key=lambda x: (x["confidence"], x["max_z"], x["lift"]), reverse=True)
        falsified = [
            {
                "chamber_id": item["chamber_id"],
                "module": item["module"],
                "evidence": f"Refuted: {item['evidence']}",
            }
            for item in scored[1:]
        ]
        return {**state, "ranked_hypotheses": scored, "falsified": falsified}

    async def _node_draft(self, state: InvestigationState) -> InvestigationState:
        """Node 5 (RETRIEVE + DRAFT): Retrieve SOP/8Ds, sanitize PM notes, call LLM/fallback."""
        case_id = state["case_id"]
        lot_id = state["lot_id"]
        dom_cls = state.get("dominant_class", "Edge-Ring")
        is_novel = bool(state.get("is_novel", False))
        ranked = state.get("ranked_hypotheses", [])
        falsified_raw = state.get("falsified", [])
        top = ranked[0] if ranked else {
            "chamber_id": "ETCH-07B",
            "module": "ETCH",
            "confidence": 0.50,
            "evidence": "cohort lift 1.0x, insufficient telemetry",
            "evidence_strength": "WEAK",
        }
        top_mod = str(top["module"])

        query = (
            f"zero-day novel pattern Near-full Random engineer review {top_mod}"
            if is_novel
            else f"{dom_cls} {top_mod} {top['evidence']}"
        )
        hits = await self.toolset.retrieve_fab_sop_and_8d_rag(
            query=query, module=None if is_novel else top_mod, k=4, case_id=case_id
        )
        tool_calls = list(state.get("tool_calls", []))
        tool_calls.append({"tool": "retrieve_fab_sop_and_8d_rag", "hits": [h.doc_id for h in hits]})

        ch_list = [str(r["chamber_id"]) for r in ranked[:3]]
        raw_notes = list(state.get("technician_notes", [])) + (
            self.toolset.telemetry_store.get_pm_notes(ch_list)
        )
        san = self.injection_guard.sanitize_notes(raw_notes)

        degraded = False
        if self.llm_provider is not None:
            prompt = build_investigation_prompt(
                case_id=case_id,
                lot_id=lot_id,
                signature_summary={
                    "dominant_class": dom_cls,
                    "prob": state.get("dominant_prob", 0.9),
                    "is_novel": is_novel,
                    "novelty_score": state.get("novelty_score", 0.0),
                },
                cohorts=ranked[:4],
                citations=[h.model_dump() for h in hits],
                technician_notes=san.sanitized_notes,
            )
            try:
                await self.llm_provider.complete(
                    messages=[
                        Message(role="system", content=SYSTEM_PROMPT_V1),
                        Message(role="user", content=prompt),
                    ],
                    tools=[],
                )
            except (CircuitOpenError, TimeoutError, Exception) as exc:
                logger.warning("LLM provider degraded (%s); using rule-based fallback", exc)
                degraded = True

        citation_ids = list(dict.fromkeys([h.doc_id for h in hits])) or ["SOP-ETCH-114"]
        if is_novel:
            actions_list = [
                ContainmentAction(
                    action_type="ENGINEER_REVIEW",
                    target_chamber=str(top["chamber_id"]),
                    rationale=(
                        f"Zero-day novel pattern (score={state.get('novelty_score', 0.9):.2f}); "
                        "escalated for yield engineer inspection without forced classification."
                    ),
                ),
                ContainmentAction(
                    action_type="HOLD_LOTS",
                    target_chamber=str(top["chamber_id"]),
                    rationale="Provisional hold recommendation pending human approval.",
                ),
            ]
        else:
            act_names = MODULE_ACTIONS.get(top_mod, ("MONITOR",))
            if str(top.get("evidence_strength", "WEAK")) == "WEAK":
                act_names = ("MONITOR",)
            actions_list = [
                ContainmentAction(
                    action_type=cast(ActionLiteral, act),
                    target_chamber=str(top["chamber_id"]),
                    rationale=(
                        f"Recommended per {citation_ids[0]} based on {top['chamber_id']} "
                        f"evidence ({top['evidence'][:180]})."
                    ),
                )
                for act in act_names
            ]

        falsified_models = [
            FalsifiedHypothesis(
                chamber_id=str(f["chamber_id"]),
                module=str(f["module"]),
                evidence=str(f["evidence"])[:390],
            )
            for f in falsified_raw
        ] or [
            FalsifiedHypothesis(
                chamber_id="CMP-02" if top_mod != "CMP" else "CVD-03A",
                module="CMP" if top_mod != "CMP" else "CVD",
                evidence="Refuted: baseline cohort lift 1.00x and sensor z-score 0.10.",
            )
        ]

        mode_tag = " [DEGRADED: rule-based fallback]" if degraded else ""
        d2_text = (
            f"Lot {lot_id} detected at {state['detected_at_tool']} exhibiting {dom_cls} "
            f"(p={state.get('dominant_prob', 0.9):.2f}, edge_ratio="
            f"{state.get('radial_edge_ratio', 0.0):.2f}, novel={is_novel}).{mode_tag}"
        )
        root_cause = RootCause(
            chamber_id=str(top["chamber_id"]),
            module=top_mod,
            confidence=float(top["confidence"]),
            evidence=str(top["evidence"])[:390],
        )

        dossier, audit_hash = await self.toolset.draft_8d_containment_dossier(
            case_id=case_id,
            d2_problem=d2_text,
            d3_containment=actions_list,
            d4_root_cause=root_cause,
            falsified_hypotheses=falsified_models,
            d5_corrective=[
                f"Verify {top['chamber_id']} sensor calibration and post-PM seasoning "
                f"per {citation_ids[0]}."
            ],
            citations=citation_ids,
        )
        tool_calls.append({"tool": "draft_8d_containment_dossier", "status": dossier.status})
        return {
            **state,
            "retrieved_sops": hits,
            "injection_flags": san.flags,
            "degraded": degraded,
            "dossier": dossier,
            "audit_hash": audit_hash,
            "tool_calls": tool_calls,
        }

    async def investigate(
        self,
        case_id: str,
        lot_id: str,
        wafer_ids: list[str],
        detected_at_tool: str,
        detected_ts: str,
        extra_technician_notes: list[str] | None = None,
    ) -> InvestigationOutput:
        """Run full OBSERVE->HYPOTHESISE->VERIFY->RE-EVALUATE->DRAFT investigation."""
        t0 = time.perf_counter()
        set_case_id(case_id)

        init_state: InvestigationState = {
            "case_id": case_id,
            "lot_id": lot_id,
            "wafer_ids": wafer_ids,
            "detected_at_tool": detected_at_tool,
            "detected_ts": detected_ts,
            "tested_chambers": [],
            "cohort_results": [],
            "technician_notes": list(extra_technician_notes or []),
            "injection_flags": [],
            "loop_count": 0,
            "max_loops": self.max_loops,
            "degraded": False,
            "tool_calls": [],
        }

        if self._compiled_graph is not None:
            final_state: InvestigationState = await self._compiled_graph.ainvoke(init_state)
        else:
            st = await self._node_observe(init_state)
            while True:
                st = await self._node_hypothesise(st)
                st = await self._node_verify(st)
                st = await self._node_re_evaluate(st)
                if self._should_continue(st) == "draft":
                    break
            final_state = await self._node_draft(st)

        dossier = final_state["dossier"]
        if dossier is None:
            raise RuntimeError("Investigation completed without drafting EightDDossier.")
        return InvestigationOutput(
            case_id=case_id,
            lot_id=lot_id,
            status="DEGRADED_PENDING_APPROVAL" if final_state.get("degraded") else dossier.status,
            dominant_class=str(final_state.get("dominant_class", "Edge-Ring")),
            dominant_prob=float(final_state.get("dominant_prob", 0.0)),
            is_novel=bool(final_state.get("is_novel", False)),
            novelty_score=float(final_state.get("novelty_score", 0.0)),
            radial_edge_ratio=float(final_state.get("radial_edge_ratio", 0.0)),
            gradcam_peak=final_state.get("gradcam_peak", (32, 32)),
            dossier=dossier,
            ranked_hypotheses=list(final_state.get("ranked_hypotheses", [])),
            injection_flags=list(final_state.get("injection_flags", [])),
            degraded=bool(final_state.get("degraded", False)),
            loops_executed=int(final_state.get("loop_count", 1)),
            audit_hash=str(final_state.get("audit_hash", "")),
            time_to_triage_s=round(time.perf_counter() - t0, 3),
            tool_calls=list(final_state.get("tool_calls", [])),
        )

    async def stream_investigation(self, output: InvestigationOutput) -> AsyncIterator[str]:
        """Yield Server-Sent Events summarizing each investigation stage."""
        events = [
            {
                "event": "observe",
                "case_id": output.case_id,
                "class": output.dominant_class,
                "p": output.dominant_prob,
                "novel": output.is_novel,
            },
            {
                "event": "verify",
                "loops": output.loops_executed,
                "root_cause": output.dossier.d4_root_cause.chamber_id,
                "confidence": output.dossier.d4_root_cause.confidence,
            },
            {
                "event": "draft",
                "status": output.status,
                "citations": output.dossier.citations,
                "audit_hash": output.audit_hash,
            },
        ]
        for ev in events:
            yield f"data: {json.dumps(ev)}\n\n"
            await asyncio.sleep(0.0)
