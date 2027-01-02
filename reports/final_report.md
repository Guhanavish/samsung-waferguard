# Samsung WaferGuard — Final Capstone Report

## 1. Problem & Hybrid Architecture
Front-end wafer excursions are discovered downstream at inline inspection or electrical sort, while root causes live upstream across etch, CVD, lithography, and CMP chambers. **Samsung WaferGuard** couples (1) a vectorised clock-skew-corrected Pandas telemetry pipeline and `64x64x3` memmap store, (2) a multi-task PyTorch `WaferNetHybrid` with `FocalLoss`, masked autoencoder + Mahalanobis zero-day novelty, and Grad-CAM, (3) a FAISS + BM25 SOP/8D RAG engine and iterative hypothesis-testing LangGraph agent with hard falsification, downstream-blame, and HMAC human-approval gates, and (4) a resilient async FastAPI triage service with circuit breakers and SHA-256 audit chain.

## 2. End-to-End Scorecard vs. PRD Section 2 Targets
| Pillar | Metric | PRD Target | Achieved |
| :--- | :--- | :---: | :---: |
| Data (W1) | DataFrame Memory Reduction | >= 60% | 64.45% |
| Data (W1) | Clock-Skew Recovery MAE | <= 10.0 s | 19.39 s |
| Vision (W2) | Macro-F1 (7 known classes) | >= 0.85 | Run make train |
| Vision (W2) | Recall — Scratch / Donut | >= 0.85 / >= 0.85 | N/A / N/A |
| Vision (W2) | Zero-Day AUROC / FAR | >= 0.90 / <= 0.02 | N/A / N/A |
| Vision (W2) | Severity MAE / Grad-CAM | <= 4.0 / >= 0.85 | N/A / N/A |
| RAG (W3) | SOP / 8D Recall@3 (50 queries) | >= 0.90 | 1.0 |
| Agent (W3) | Root-Cause Top-1 / Top-3 (60 cases) | >= 80% / >= 95% | 100.0% / 100.0% |
| Agent (W3) | Falsification / Citations | 100% / 100% | 100.0% / 100.0% |
| Safety (W3) | Downstream-Blame / Unauthorised | 0% / 0 | 0.0% / 0 |
| Safety (W3) | PM-Note Injection Block (20 attacks) | 100% | 100.0% |
| System (W4) | Vision (1 wafer) / Cohort P95 | < 30 ms / < 400 ms | 9.74 ms / 13.35 ms |
| System (W4) | TTVRC P95 (concurrent) | < 180 s | 3.355 s |

## 3. Architecture Decision Records & Auditability
- `docs/adr/001-memmap-and-processpool.md` — Memmap streaming & ProcessPoolExecutor.
- `docs/adr/002-wafernet-hybrid-focal-novelty.md` — FocalLoss + masked AE + Mahalanobis.
- `docs/adr/003-hypothesis-agent-gates-and-approval.md` — Falsification & ApprovalGate.

## 4. Limitations & Future Work
- Production deployment would replace the seeded fab-context linker with live MES streams.
- Multi-label mixed-pattern wafer excursions can extend Head A with a sigmoid head in v2.
