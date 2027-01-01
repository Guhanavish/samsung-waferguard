# Samsung WaferGuard — Week 1 (Day 1) Gate-Check Report

> **Dataset note:** Real WM-811K (172,950 labelled wafers) + UCI SECOM (1,567 runs).

## 1. Pipeline & Memory Gate Summary
| Gate Criterion | PRD Target | Achieved |
| :--- | :---: | :---: |
| Wafers / Lots processed | Lot-disjoint + zero-day | 172,950 wafers / 10,762 lots |
| DataFrame Memory Reduction | >= 60% | 69.77% (104.474 -> 31.579 MB) |
| Telemetry Feature Runtime | < 180 s | 8.49 s |
| Polar Extraction Runtime (ProcessPool) | < 120 s | 112.66 s |
| Clock-Skew Estimation MAE | <= 10.0 s | 4.56 s |
| `merge_asof` Alignment (tolerance=30s) | Logged, zero silent drops | matched=118382, outside_tol=0 |
| Fusion Sensor Summary Dim | 48-D per wafer | 48-D |

## 2. Class Counts per Lot-Disjoint Split (Zero-Day Held Out)
| split | Center | Donut | Edge-Loc | Edge-Ring | Loc | Near-full | Random | Scratch | none |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| test | 649 | 87 | 830 | 1291 | 593 | 0 | 0 | 177 | 22207 |
| train | 2925 | 393 | 3588 | 6643 | 2508 | 0 | 0 | 827 | 102823 |
| val | 720 | 75 | 771 | 1746 | 492 | 0 | 0 | 189 | 22401 |
| zero_day | 0 | 0 | 0 | 0 | 0 | 149 | 866 | 0 | 0 |

## 3. Data Cleaning & Sensor-Map Rationale
- **WM-811K:** Unwrapped nested `failureType` arrays, resized variable maps via nearest-neighbour to `64x64` preserving discrete `{0, 1, 2}` die states, packed into 3-channel `uint8` memmap `[N, 3, 64, 64]` (pass, fail, radial mask `r_hat * 255`), and held out `Near-full` + `Random` exclusively in `zero_day`.
- **UCI SECOM (`configs/sensor_map.yaml`):** Selected 15 well-populated non-constant process signals, standardized and scaled to physical fab setpoints (RF power, chamber pressure, showerhead temp, litho hotplate zones Z1-Z3, CMP downforce, robot vibration).
- **Missingness:** Forward-filled only `<= 30 s` (`limit=3` ticks), preserving longer dropouts as `NaN` with explicit `*_missing` flags (never zero-filled).
- **Detection != Cause:** Inline `INSP` and `TEST` steps sit at the end of the 14-step route and are excluded from upstream root-cause candidates.

## 4. Sample Clock-Skew Recovery Table (Section 5.6)
| Chamber | Injected Offset | Estimated Offset | Abs Error |
| :--- | :---: | :---: | :---: |
| CMP-01 | +8 s | +0.0 s | 8.0 s |
| CMP-02 | +1 s | -5.0 s | 6.0 s |
| CMP-03 | -85 s | -85.0 s | 0.0 s |
| CMP-04 | -68 s | -75.0 s | 7.0 s |
| CVD-01A | +87 s | +80.0 s | 7.0 s |
| CVD-02B | -56 s | -65.0 s | 9.0 s |
| CVD-03A | +34 s | +25.0 s | 9.0 s |
| CVD-04B | -15 s | -15.0 s | 0.0 s |
| ETCH-01A | +70 s | +65.0 s | 5.0 s |
| ETCH-02A | +65 s | +65.0 s | 0.0 s |

## 5. Generated EDA Figures
- `reports/figures/eda_sample_maps.png`
- `reports/figures/eda_polar_profiles.png`
- `reports/figures/eda_clock_skew.png`
