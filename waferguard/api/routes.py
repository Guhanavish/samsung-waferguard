"""FastAPI routes for excursion triage, SSE streaming, human approval, and HTML triage UI."""

from __future__ import annotations

from typing import Annotated, Any, cast

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import HTMLResponse, StreamingResponse

from waferguard.agent.gates import UnauthorisedActionError
from waferguard.api.deps import AppContainer
from waferguard.api.schemas import (
    ApprovalRequest,
    ApprovalResponse,
    ExcursionCreateRequest,
    ExcursionCreateResponse,
    ExcursionDetailResponse,
    HealthResponse,
)

router = APIRouter()

TRIAGE_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Samsung WaferGuard — Yield Triage Console</title>
<style>
  body { font-family: ui-sans-serif, system-ui, sans-serif; background: #fff; color: #111;
         max-width: 960px; margin: 2rem auto; padding: 0 1.25rem; line-height: 1.5; }
  h1 { font-size: 1.35rem; border-bottom: 1px solid #111; padding-bottom: 0.5rem; }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 1.5rem; margin-top: 1.25rem; }
  .card { border: 1px solid #d4d4d4; padding: 1rem; border-radius: 4px; }
  canvas { border: 1px solid #111; width: 220px; height: 220px; image-rendering: pixelated; }
  pre { background: #f6f6f6; padding: 0.75rem; overflow-x: auto; font-size: 0.82rem; }
  button { background: #111; color: #fff; border: 0; padding: 0.5rem 1rem; cursor: pointer; }
  input { border: 1px solid #999; padding: 0.4rem; width: 100%; box-sizing: border-box; }
  label { display: block; font-size: 0.82rem; font-weight: 600; margin-top: 0.6rem; }
</style>
</head>
<body>
  <h1>Samsung WaferGuard — Fab Excursion Triage &amp; Grad-CAM Console</h1>
  <div class="grid">
    <div class="card">
      <h3>Submit Excursion</h3>
      <label>Lot ID</label><input id="lot" value="LOT-46213" />
      <label>Wafer IDs</label><input id="wids" value="LOT-46213-W01,LOT-46213-W02" />
      <label>Detected At Tool</label><input id="tool" value="INSP-11" />
      <p><button onclick="runTriage()">Run Investigation</button></p>
      <canvas id="camCanvas" width="64" height="64"></canvas>
      <p style="font-size:0.8rem;color:#555;">Wafer Map + Grad-CAM Peak Overlay (64x64)</p>
    </div>
    <div class="card">
      <h3>8D Containment Dossier (Human Approval Required)</h3>
      <pre id="out">Submit an excursion to view ranked hypotheses and citations.</pre>
    </div>
  </div>
<script>
function drawOverlay(peak) {
  const ctx = document.getElementById('camCanvas').getContext('2d');
  ctx.fillStyle = '#f5f5f5'; ctx.fillRect(0, 0, 64, 64);
  ctx.beginPath(); ctx.arc(32, 32, 30, 0, Math.PI * 2);
  ctx.fillStyle = '#d9e6f2'; ctx.fill(); ctx.strokeStyle = '#111'; ctx.stroke();
  if (peak && peak.length === 2) {
    const grd = ctx.createRadialGradient(peak[1], peak[0], 1, peak[1], peak[0], 10);
    grd.addColorStop(0, 'rgba(200,20,20,0.9)');
    grd.addColorStop(1, 'rgba(200,20,20,0)');
    ctx.fillStyle = grd; ctx.fillRect(0, 0, 64, 64);
  }
}
async function runTriage() {
  const w = document.getElementById('wids').value.split(',').map(s => s.trim()).filter(Boolean);
  const payload = {
    lot_id: document.getElementById('lot').value.trim(),
    wafer_ids: w,
    detected_at_tool: document.getElementById('tool').value.trim(),
    detected_ts: new Date().toISOString()
  };
  const r1 = await fetch('/v1/excursions', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(payload)
  });
  const d1 = await r1.json();
  const r2 = await fetch('/v1/excursions/' + d1.case_id);
  const d2 = await r2.json();
  document.getElementById('out').textContent = JSON.stringify(d2, null, 2);
  drawOverlay(d2.signature ? d2.signature.gradcam_peak : [32, 32]);
}
drawOverlay([61, 33]);
</script>
</body>
</html>
"""


def _get_container(request: Request) -> AppContainer:
    """Resolve singleton ``AppContainer`` from ``app.state``."""
    container: AppContainer = request.app.state.container
    return container


@router.get("/", response_class=HTMLResponse)
async def triage_console() -> HTMLResponse:
    """Serve minimalist HTML triage console with wafer map + Grad-CAM overlay."""
    return HTMLResponse(content=TRIAGE_HTML)


@router.get("/v1/health", response_model=HealthResponse)
async def health(
    container: Annotated[AppContainer, Depends(_get_container)],
) -> HealthResponse:
    """Return service health, circuit-breaker states, and audit hash-chain status."""
    breakers = container.breaker_states()
    degraded = any(st != "CLOSED" for st in breakers.values())
    return HealthResponse(
        status="degraded" if degraded else "ok",
        model_version=container.vision_engine.model_version,
        sop_sections_loaded=len(container.retriever.index.chunks),
        audit_chain_valid=container.audit_log.verify_chain(),
        breakers=breakers,
    )


@router.post("/v1/excursions", response_model=ExcursionCreateResponse, status_code=202)
async def create_excursion(
    payload: ExcursionCreateRequest,
    container: Annotated[AppContainer, Depends(_get_container)],
) -> ExcursionCreateResponse:
    """Open an excursion investigation and return 202 with SSE stream URL."""
    case_id = container.next_case_id()
    result = await container.agent.investigate(
        case_id=case_id,
        lot_id=payload.lot_id,
        wafer_ids=payload.wafer_ids,
        detected_at_tool=payload.detected_at_tool,
        detected_ts=payload.detected_ts,
    )
    container.cases[case_id] = result
    return ExcursionCreateResponse(
        case_id=case_id,
        status="INVESTIGATING",
        stream_url=f"/v1/excursions/{case_id}/stream",
    )


@router.get("/v1/excursions/{case_id}", response_model=ExcursionDetailResponse)
async def get_excursion(
    case_id: str,
    container: Annotated[AppContainer, Depends(_get_container)],
) -> ExcursionDetailResponse:
    """Retrieve completed excursion signature, root cause, falsifications, and audit hash."""
    res = container.cases.get(case_id)
    if res is None:
        raise HTTPException(status_code=404, detail=f"Case {case_id} not found")
    return ExcursionDetailResponse(
        case_id=res.case_id,
        status=res.status,
        signature={
            "class": res.dominant_class,
            "p": res.dominant_prob,
            "novelty_score": res.novelty_score,
            "radial_edge_ratio": res.radial_edge_ratio,
            "gradcam_peak": list(res.gradcam_peak),
        },
        root_cause={
            "chamber_id": res.dossier.d4_root_cause.chamber_id,
            "module": res.dossier.d4_root_cause.module,
            "confidence": res.dossier.d4_root_cause.confidence,
        },
        falsified=[
            {"chamber_id": f.chamber_id, "evidence": f.evidence}
            for f in res.dossier.falsified_hypotheses
        ],
        citations=res.dossier.citations,
        recommended_actions=[a.action_type for a in res.dossier.d3_containment],
        requires_human_approval=True,
        audit_hash=res.audit_hash,
        time_to_triage_s=res.time_to_triage_s,
    )


@router.get("/v1/excursions/{case_id}/stream")
async def stream_excursion(
    case_id: str,
    container: Annotated[AppContainer, Depends(_get_container)],
) -> StreamingResponse:
    """Stream investigation progress events as Server-Sent Events."""
    res = container.cases.get(case_id)
    if res is None:
        raise HTTPException(status_code=404, detail=f"Case {case_id} not found")
    return StreamingResponse(
        container.agent.stream_investigation(res), media_type="text/event-stream"
    )


@router.post("/v1/dossiers/{case_id}/approve", response_model=ApprovalResponse)
async def approve_dossier(
    case_id: str,
    payload: ApprovalRequest,
    container: Annotated[AppContainer, Depends(_get_container)],
) -> ApprovalResponse:
    """Human engineer approval gate: executes containment actions ONLY with valid signed token."""
    res = container.cases.get(case_id)
    if res is None:
        raise HTTPException(status_code=404, detail=f"Case {case_id} not found")
    try:
        outcome = container.approval_gate.execute_approved_actions(
            dossier=res.dossier,
            engineer_id=payload.engineer_id,
            approval_token=payload.approval_token,
            decision=payload.decision,
        )
    except UnauthorisedActionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc

    return ApprovalResponse(
        case_id=case_id,
        status=payload.decision,
        engineer_id=payload.engineer_id,
        executed_actions=cast(list[dict[str, Any]], outcome["executed_actions"]),
        audit_hash=str(outcome["audit_hash"]),
    )
