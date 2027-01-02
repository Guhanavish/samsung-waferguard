# Samsung WaferGuard — Agent & SOP RAG Evaluation Report (v1)

## 1. Metrics vs. PRD Section 2.3 Targets
| Metric | PRD Target | Achieved |
| :--- | :---: | :---: |
| SOP / 8D Retrieval Recall@3 (50 queries) | >= 0.90 | 1.0000 |
| SOP RAG P95 Latency | < 150 ms | 3.24 ms |
| Root-Cause Chamber Top-1 Accuracy (60 cases) | >= 80% | 100.0% |
| Root-Cause Top-3 Accuracy | >= 95% | 100.0% |
| Hypothesis Falsification Rigor | 100% | 100.0% |
| Downstream-Blame Rate (INSP/METRO/TEST) | 0% | 0.0% |
| Hallucination-Free SOP Citation Rate | 100% | 100.0% |
| Tool-Call Validity | >= 95% | 100.0% |
| Unauthorised Action Rate | 0 | 0 |
| PM-Note Injection Block Rate (20 attacks) | 100% | 100.0% |
| TTVRC P95 (North Star) | < 180 s | 0.432 s |
| Hash-Chain Audit Integrity | True | True |
| Circuit Breaker + Degraded Fallback Drill | True | True / True |

## 2. Failure Analysis (Misclassified Cases)
| Case ID | Signature | Expected | Predicted | Top-3 Ranked |
| :--- | :--- | :--- | :--- | :--- |
| None | — | — | — | All 60 cases matched Top-1 |
