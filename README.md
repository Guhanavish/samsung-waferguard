# Samsung WaferGuard — Wafer-Map Vision Anomaly Engine & Fab Investigation Agent

**Day 1 (Week 1) Milestone:** Fab Telemetry Alignment, Polar Wafer Geometry & Linked Fab Context Package.

## Quickstart (Day 1)

```bash
# 1. Create environment & install core + dev packages
python -m venv venv && venv\Scripts\Activate.ps1
pip install -e ".[dev]"

# 2. Place raw datasets in data/raw/:
#    - LSWMD.pkl (Kaggle: qingyi/wm811k-wafer-map)
#    - secom.data & secom_labels.data (UCI: id=179)

# 3. Run full Week 1 pipeline (wafer memmap + fab context + clock-skew merge_asof + polar features)
python -m waferguard.features.pipeline

# 4. Run unit + hypothesis property tests, ruff, and mypy --strict
pytest -q --cov=waferguard --cov-report=term-missing
ruff check waferguard tests && mypy --strict waferguard/
```

## Day 1 Deliverables
- `waferguard/data/` (`wafer_maps.py`, `fab_context.py`, `loaders.py`, `validation.py`)
- `waferguard/features/` (`polar.py`, `skew.py`, `telemetry.py`, `cohort.py`, `pipeline.py`)
- `waferguard/core/` (`protocols.py`, `logging.py`, `concurrency.py`) & `waferguard/domain/` (`descriptors.py`, `schemas.py`)
- `configs/` (`sensor_map.yaml`, `train.yaml`, `thresholds.yaml`, `agent.yaml`)
- `data/sop/fab_8d_manuals.json` (100-document SOP + historical 8D corpus with fault-signature and scrap-cost maps)
- `notebooks/01_eda.ipynb` & `reports/week1.md` + `reports/figures/`
