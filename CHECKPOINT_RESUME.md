# Samsung WaferGuard v1.0 — Reboot / Resume Checkpoint

Created 2027-01-02 before reboot. Working dir: `G:\Intern\Proj 5\Code\samsung-waferguard`
Remote: `https://github.com/Guhanavish/samsung-waferguard` (branch `main`)

## Preserved on disk / in git
- All three raw datasets in `data/raw/` (`LSWMD.pkl` 2.1 GB, `secom.data`, `secom_labels.data`).
- All Week 1 processed artifacts in `data/processed/` (memmap `[172950,3,64,64]`,
  polar features, telemetry, fab context, `pipeline_summary.json`) + executed `notebooks/01_eda.ipynb`.
- Full v1.0 source overlay (`samsung-waferguard-v1.zip`) applied and committed as checkpoint.
- Memory fixes applied to `waferguard/core/concurrency.py` (per-span memmap offset, 8-worker cap)
  and `waferguard/features/polar.py` (`np.count_nonzero`, float32 grids + `einsum`) so the
  real 172,950-wafer pipeline passes in 240.93 s (polar 55.6 s, telemetry 7.96 s).

## Lost on reboot (NO persisted checkpoints in `waferguard.models.train`)
- The running 12-run Week 2 GPU training (`--epochs 8 --batch-size 512`) keeps its
  best state_dicts in memory and only writes `artifacts/models/v1/` at the very end.
  Reboot will lose the 8 completed runs (~2 h) and require a full restart (~2.5–3 h).

## Exact resume commands after reboot
```powershell
Set-Location "G:\Intern\Proj 5\Code\samsung-waferguard"
# venv + CUDA torch 2.6.0+cu124 + .[vision,agent,dev] already installed
.\venv\Scripts\python.exe -m waferguard.features.pipeline              # ~4 min (already done, optional)
.\venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb
.\venv\Scripts\python.exe -u -m waferguard.models.train --epochs 8 --batch-size 512
.\venv\Scripts\python.exe -m waferguard.rag.index
.\venv\Scripts\python.exe -m waferguard.evaluation.agent_eval
.\venv\Scripts\python.exe -m waferguard.evaluation.perf_eval
.\venv\Scripts\python.exe -m waferguard.evaluation.final_report
.\venv\Scripts\python.exe -m ruff format waferguard tests
.\venv\Scripts\python.exe -m ruff check --fix waferguard tests
.\venv\Scripts\python.exe -m ruff check waferguard tests
.\venv\Scripts\python.exe -m ruff format --check waferguard tests
.\venv\Scripts\python.exe -m mypy --strict waferguard/
.\venv\Scripts\python.exe -m pytest -q --cov=waferguard --cov-report=term-missing
# then commit, tag v1.0, push main + v1.0, build final submission ZIP
```

## Last observed Week 2 run metrics (8/12 runs, in-memory only)
- best val macro-F1: `wafernet_no_aug` 0.8095 (test F1 0.8269, AUROC 0.9852)
- `wafernet_gamma0` val 0.7916, `gamma1` 0.7679, `gamma2_full` 0.7568, `gamma3` 0.7559,
  `no_attention` 0.7774, `no_sampler` 0.7959, `lr_0p1` 0.7812.
