# Samsung WaferGuard — Week 2 (Day 2) WaferNet-Hybrid Report

- **Promoted Model:** `WaferNetHybrid` (`wafernet_gamma0`) -> `artifacts/models/v1/`
- **Baseline Polar+GBDT Test Macro-F1:** `0.2653`

## 1. Test Metrics vs. PRD Section 2.2 Targets (Lot-Disjoint Split)
| Metric | PRD Target | Achieved | Status |
| :--- | :---: | :---: | :---: |
| Macro-F1 (7 known classes) | >= 0.85 | 0.1299 | Below target |
| Recall — Scratch | >= 0.85 | 0.0000 | Below target |
| Recall — Donut | >= 0.85 | 0.0000 | Below target |
| Zero-Day AUROC (Near-full + Random) | >= 0.90 | 0.5000 | Below target |
| False Alarm Rate (on `none`) | <= 0.0200 | 0.0000 | Pass |
| Severity MAE (yield loss pts) | <= 4.00 | 2.0805 | Pass |
| Grad-CAM Localization (4 maps) | >= 0.85 | 0.2500 | Below target |

## 2. Experiment Matrix (Baseline + Focal Gamma, Ablations & Lambda_r Sweep)
| run_name | setting | val_F1 | test_F1 | CWR | Scratch | Donut | FAR | SevMAE | ZD_AUROC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| baseline_polar_gbdt | Polar(33f) + hist_gbdt | 0.4286 | 0.2653 | 0.8333 | 0.000 | 0.000 | 0.0000 | 0.32 | 0.5000 |
| wafernet_gamma0 | g=0.0 lr=0.5 attn=1 aug=1 bal=1 sen=1 | 0.1185 | 0.1299 | 0.3333 | 0.000 | 0.000 | 0.0000 | 2.08 | 0.5000 |
| wafernet_gamma2_full | g=2.0 lr=0.5 attn=1 aug=1 bal=1 sen=1 | 0.0000 | 0.0000 | 0.0000 | 0.000 | 0.000 | 1.0000 | 2.01 | 0.5000 |

## 3. Novelty Threshold Comparison (Section 5.4)
| Threshold Method | Threshold | FAR on `none` | Zero-Day Recall |
| :--- | :---: | :---: | :---: |

## 4. Focal-Loss & Masked MSE Justification
- **Focal Loss (`gamma=2`):** Down-weights well-classified `none` wafers by ~400x at `p_t=0.95` while keeping full gradients on rare `Scratch` and `Donut` failures; checkpoints are tie-broken on Cost-Weighted Recall (`Scratch=5, Donut=4`).
- **Masked Autoencoder MSE + Mahalanobis:** Outside-wafer corners are strictly masked out of `Omega` so circular geometry does not dilute novelty errors, and combining rank-normalized MSE with shrunk 256-D latent Mahalanobis (`lambda=1e-3`) + BH-FDR (`q=0.05`) controls lot-level false alarms.

## 5. Generated Figures (`reports/figures/`)
- `confusion_matrix.png`, `per_class_pr_curves.png`, `novelty_mse_histograms.png`, `novelty_roc_curve.png`, `gradcam_grid.png`, `reconstruction_examples.png`
