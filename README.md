# Samsung WaferGuard — Wafer-Map Vision Anomaly Engine & Fab Investigation Agent

Production-shaped semiconductor yield triage platform spanning four integrated layers:
1. **Fab Telemetry & Polar Geometry (Day 1 / Week 1):** Streams WM-811K wafer maps into a `64x64x3` `uint8` memmap (`wafer_maps.npy`), links UCI SECOM process signals via `configs/sensor_map.yaml`, recovers per-tool clock skew (`+-120 s` cross-correlation), runs `merge_asof(..., by='chamber_id', tolerance='30s')`, and computes polar features in parallel via `ProcessPoolExecutor`.
2. **WaferNet-Hybrid Vision Engine (Day 2 / Week 2):** Residual CNN + `SpatialAttention` with 3 heads — 7-class `FocalLoss` classifier (CWR model selection), masked `ConvTranspose2d` autoencoder + shrunk Mahalanobis + BH-FDR zero-day novelty detector (`Near-full` + `Random` held out), and 48-D sensor fusion severity head — plus `Grad-CAM` spatial overlays.
3. **SOP/8D Hybrid RAG & Hypothesis-Testing Agent (Day 3 / Week 3):** 100-doc `data/sop/fab_8d_manuals.json` indexed in `FAISS IndexFlatIP` + `BM25`, 4 Pydantic-typed tools, LangGraph `OBSERVE -> HYPOTHESISE -> VERIFY -> RE-EVALUATE -> DRAFT` (<= 4 loops), `DownstreamBlameGate`, `FalsificationGate`, `CitationValidator`, `TechnicianNoteInjectionGuard`, and signed `ApprovalGate`.
4. **Hardened FastAPI Triage Service (Day 4 / Week 4):** `@circuit_breaker`, SHA-256 `HashChainAuditLog` (`verify_chain()`), `asyncio.TaskGroup`, SSE streaming, HTML Grad-CAM triage console (`GET /`), Docker packaging, 3 ADRs, `ruff`, `mypy --strict`, and `>= 80%` test coverage.

## Quickstart (< 5 Commands)

```bash
# 1. Create venv & install full stack (install CUDA PyTorch wheel first on GPU)
python -m venv venv && venv\Scripts\Activate.ps1
pip install -e ".[vision,agent,dev]"

# 2. Place LSWMD.pkl, secom.data, and secom_labels.data in data/raw/, then run full pipeline
python -m waferguard.features.pipeline && python -m waferguard.models.train
python -m waferguard.rag.index && python -m waferguard.evaluation.agent_eval
python -m waferguard.evaluation.perf_eval && python -m waferguard.evaluation.final_report

# 3. Verify quality gates & launch triage API + HTML Grad-CAM console
pytest -q --cov=waferguard && ruff check waferguard tests && mypy --strict waferguard/
uvicorn waferguard.api.main:app --host 0.0.0.0 --port 8000
```

## Docker

```bash
docker compose up --build
```
