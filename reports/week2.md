# Samsung WaferGuard — Week 2 (Day 2) WaferNet-Hybrid Report

- **Promoted Model:** `WaferNetHybrid` (`wafernet_no_aug`) -> `artifacts/models/v1/`
- **Baseline Polar+GBDT Test Macro-F1:** `0.6817`

## 1. Test Metrics vs. PRD Section 2.2 Targets (Lot-Disjoint Split)
| Metric | PRD Target | Achieved | Status |
| :--- | :---: | :---: | :---: |
| Macro-F1 (7 known classes) | >= 0.85 | 0.8269 | Below target |
| Recall — Scratch | >= 0.85 | 0.6554 | Below target |
| Recall — Donut | >= 0.85 | 0.9195 | Pass |
| Zero-Day AUROC (Near-full + Random) | >= 0.90 | 0.9852 | Pass |
| False Alarm Rate (on `none`) | <= 0.0200 | 0.0246 | Below target |
| Severity MAE (yield loss pts) | <= 4.00 | 0.2459 | Pass |
| Grad-CAM Localization (7 maps) | >= 0.85 | 0.7143 | Below target |

## 2. Experiment Matrix (Baseline + Focal Gamma, Ablations & Lambda_r Sweep)
| run_name | setting | val_F1 | test_F1 | CWR | Scratch | Donut | FAR | SevMAE | ZD_AUROC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| baseline_polar_gbdt | Polar(33f) + lightgbm | 0.6580 | 0.6817 | 0.7322 | 0.311 | 0.897 | 0.0983 | 0.27 | 0.5000 |
| wafernet_gamma0 | g=0.0 lr=0.5 attn=1 aug=1 bal=1 sen=1 | 0.7916 | 0.8039 | 0.9233 | 0.904 | 0.943 | 0.0476 | 0.34 | 0.9824 |
| wafernet_gamma1 | g=1.0 lr=0.5 attn=1 aug=1 bal=1 sen=1 | 0.7679 | 0.7771 | 0.9338 | 0.915 | 0.989 | 0.0608 | 0.31 | 0.9832 |
| wafernet_gamma2_full | g=2.0 lr=0.5 attn=1 aug=1 bal=1 sen=1 | 0.7568 | 0.7660 | 0.9279 | 0.915 | 0.966 | 0.0650 | 0.33 | 0.9832 |
| wafernet_gamma3 | g=3.0 lr=0.5 attn=1 aug=1 bal=1 sen=1 | 0.7559 | 0.7625 | 0.8818 | 0.802 | 0.954 | 0.0478 | 0.89 | 0.9843 |
| wafernet_no_attention | g=2.0 lr=0.5 attn=0 aug=1 bal=1 sen=1 | 0.7774 | 0.7786 | 0.9063 | 0.893 | 0.977 | 0.0430 | 0.61 | 0.9896 |
| wafernet_no_aug | g=2.0 lr=0.5 attn=1 aug=0 bal=1 sen=1 | 0.8095 | 0.8269 | 0.8428 | 0.655 | 0.919 | 0.0246 | 0.25 | 0.9852 |
| wafernet_no_sampler | g=2.0 lr=0.5 attn=1 aug=1 bal=0 sen=1 | 0.7959 | 0.8101 | 0.8405 | 0.622 | 0.931 | 0.0255 | 0.27 | 0.9903 |
| wafernet_lr_0p1 | g=2.0 lr=0.1 attn=1 aug=1 bal=1 sen=1 | 0.7812 | 0.7868 | 0.8672 | 0.695 | 0.977 | 0.0417 | 0.70 | 0.9755 |
| wafernet_lr_0p25 | g=2.0 lr=0.25 attn=1 aug=1 bal=1 sen=1 | 0.7433 | 0.7578 | 0.9291 | 0.904 | 0.977 | 0.0729 | 0.33 | 0.9817 |
| wafernet_lr_1p0 | g=2.0 lr=1.0 attn=1 aug=1 bal=1 sen=1 | 0.7405 | 0.7488 | 0.9257 | 0.915 | 0.966 | 0.0745 | 0.29 | 0.9850 |
| wafernet_lr_2p0 | g=2.0 lr=2.0 attn=1 aug=1 bal=1 sen=1 | 0.7532 | 0.7702 | 0.9265 | 0.887 | 0.977 | 0.0674 | 0.35 | 0.9839 |
| wafernet_no_sensor_fusion | g=2.0 lr=0.5 attn=1 aug=1 bal=1 sen=0 | 0.7775 | 0.7835 | 0.8917 | 0.791 | 0.977 | 0.0446 | 0.80 | 0.9833 |

## 3. Novelty Threshold Comparison (Section 5.4)
| Threshold Method | Threshold | FAR on `none` | Zero-Day Recall |
| :--- | :---: | :---: | :---: |
| k2 | 0.069073 | 0.0222 | 0.9379 |
| k3 | 0.089983 | 0.0104 | 0.8956 |
| k4 | 0.110893 | 0.0063 | 0.8167 |
| p98_0 | 0.090652 | 0.0101 | 0.8946 |
| p99_0 | 0.119485 | 0.0049 | 0.7862 |
| p99_5 | 0.141167 | 0.0024 | 0.6828 |
| combined_mse_mahalanobis | 0.9731 | 0.0021 | 0.9429 |

## 4. Focal-Loss & Masked MSE Justification
- **Focal Loss (`gamma=2`):** Down-weights well-classified `none` wafers by ~400x at `p_t=0.95` while keeping full gradients on rare `Scratch` and `Donut` failures; checkpoints are tie-broken on Cost-Weighted Recall (`Scratch=5, Donut=4`).
- **Masked Autoencoder MSE + Mahalanobis:** Outside-wafer corners are strictly masked out of `Omega` so circular geometry does not dilute novelty errors, and combining rank-normalized MSE with shrunk 256-D latent Mahalanobis (`lambda=1e-3`) + BH-FDR (`q=0.05`) controls lot-level false alarms.

## 5. Generated Figures (`reports/figures/`)
- `confusion_matrix.png`, `per_class_pr_curves.png`, `novelty_mse_histograms.png`, `novelty_roc_curve.png`, `gradcam_grid.png`, `reconstruction_examples.png`
