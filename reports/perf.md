# Samsung WaferGuard — Performance, Concurrency & Memory Profile (`reports/perf.md`)

- **Concurrency:** `10` concurrent investigations | **Model:** `wafernet-polar-v1`

## 1. SLA Latency Table vs. PRD Section 2.4 Budgets
| Path | P50 | P95 | PRD Budget |
| :--- | :---: | :---: | :---: |
| `analyze_wafer_vision_signature` (1 wafer, CPU) | 8.43 ms | 9.74 ms | < 30 ms |
| Batch vision scoring (256 wafers) | — | 0.237 s | < 1.5 s |
| `query_upstream_chamber_cohort` (4 h window) | 11.87 ms | 13.35 ms | < 400 ms |
| Full investigation to 8D dossier (10 concurrent) | 3.211 s | 3.355 s | < 180 s |

## 2. ProcessPoolExecutor & Memmap Streaming Profile
- **Polar Extraction (320 wafers):** single-process = `0.369 s`, multi-process (2 workers) = `0.17 s` (workers open read-only `np.memmap` spans).
- **Memmap Batch Streaming (`iter_wafer_batches`):** streamed `320` wafers with peak traced Python memory **`15.78 MB`** (< 1,024 MB).
