PYTHON ?= python

.PHONY: data features train eval index serve test lint typecheck all

data:
	$(PYTHON) -m waferguard.features.pipeline --stage data

features:
	$(PYTHON) -m waferguard.features.pipeline

train:
	$(PYTHON) -m waferguard.models.train

index:
	$(PYTHON) -m waferguard.rag.index

eval:
	$(PYTHON) -m waferguard.evaluation.agent_eval

serve:
	$(PYTHON) -m uvicorn waferguard.api.main:app --host 0.0.0.0 --port 8000

test:
	$(PYTHON) -m pytest -q --cov=waferguard --cov-report=term-missing

lint:
	$(PYTHON) -m ruff check waferguard tests
	$(PYTHON) -m ruff format --check waferguard tests

typecheck:
	$(PYTHON) -m mypy --strict waferguard/

all: data features test lint typecheck
