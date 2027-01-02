# ADR-002: Multi-Task WaferNet-Hybrid with Focal Loss & Dual Novelty Scoring

- **Status:** Accepted
- **Context:** `none` dominates WM-811K while `Scratch` and `Donut` carry the highest scrap cost, and unseen excursions (`Near-full`, `Random`) must never be silently forced into a known class.
- **Decision:** Train a single residual CNN + `SpatialAttention` backbone (`z [256]`) jointly with (A) `FocalLoss` (`gamma=2`, inverse-sqrt `alpha`, CWR checkpoint tie-break), (B) masked `ConvTranspose2d` decoder ignoring out-of-wafer corners, and (C) 48-D sensor fusion severity head. Combine rank-normalised masked MSE + shrunk latent Mahalanobis (`lambda=1e-3`) with Benjamini-Hochberg FDR (`q=0.05`) for novelty.
- **Consequences:** Rare-class recall improves without sacrificing normal-wafer FAR, Grad-CAM localises defects on `res3`, and zero-day patterns trigger `NOVEL` engineer review.
