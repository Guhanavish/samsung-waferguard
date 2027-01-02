"""Integration tests for FastAPI triage API, SSE stream, HTML console, and approval gate."""

from __future__ import annotations

import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from waferguard.api.deps import build_container  # noqa: E402
from waferguard.api.main import create_app  # noqa: E402


def test_fastapi_triage_end_to_end_and_human_approval_gate() -> None:
    """Verify health, HTML UI, excursion creation, SSE stream, and signed approval gate."""
    container = build_container(use_st=False)
    app = create_app(container_override=container)

    with TestClient(app) as client:
        r_ui = client.get("/")
        assert r_ui.status_code == 200
        assert "WaferGuard" in r_ui.text

        r_h = client.get("/v1/health")
        assert r_h.status_code == 200
        assert r_h.json()["status"] == "ok"
        assert r_h.json()["audit_chain_valid"] is True

        r_post = client.post(
            "/v1/excursions",
            json={
                "lot_id": "LOT-46213",
                "wafer_ids": ["LOT-46213-W01", "LOT-46213-W02"],
                "detected_at_tool": "INSP-11",
                "detected_ts": "2026-12-07T04:12:30+09:00",
            },
        )
        assert r_post.status_code == 202
        case_id = r_post.json()["case_id"]

        r_get = client.get(f"/v1/excursions/{case_id}")
        assert r_get.status_code == 200
        body = r_get.json()
        assert body["status"] == "PENDING_APPROVAL"
        assert body["requires_human_approval"] is True
        assert body["root_cause"]["module"] not in {"INSP", "METRO", "TEST"}
        assert len(body["falsified"]) >= 1

        r_sse = client.get(f"/v1/excursions/{case_id}/stream")
        assert r_sse.status_code == 200
        assert "data:" in r_sse.text

        r_bad = client.post(
            f"/v1/dossiers/{case_id}/approve",
            json={
                "engineer_id": "ENG-HWASEONG-01",
                "approval_token": "0" * 32,
                "decision": "APPROVED",
            },
        )
        assert r_bad.status_code == 403

        valid_tok = container.approval_gate.issue_approval_token(case_id, "ENG-HWASEONG-01")
        r_ok = client.post(
            f"/v1/dossiers/{case_id}/approve",
            json={
                "engineer_id": "ENG-HWASEONG-01",
                "approval_token": valid_tok,
                "decision": "APPROVED",
            },
        )
        assert r_ok.status_code == 200
        assert r_ok.json()["status"] == "APPROVED"
