"""Structured JSON logging for WaferGuard pipelines and services."""

from __future__ import annotations

import json
import logging
import sys
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any

CASE_ID_CTX: ContextVar[str] = ContextVar("waferguard_case_id", default="")


def set_case_id(case_id: str) -> None:
    """Bind ``case_id`` to the current execution context."""
    CASE_ID_CTX.set(case_id)


def get_case_id() -> str:
    """Return the active ``case_id`` from context."""
    return CASE_ID_CTX.get()


class _JsonFormatter(logging.Formatter):
    """Single-line JSON log formatter attaching active ``case_id``."""

    def format(self, record: logging.LogRecord) -> str:
        """Serialize log record to JSON."""
        payload: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        cid = CASE_ID_CTX.get()
        if cid:
            payload["case_id"] = cid
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def get_logger(name: str, level: str = "INFO") -> logging.Logger:
    """Create or fetch a structured JSON logger."""
    logger = logging.getLogger(name)
    numeric = getattr(logging, level.upper(), logging.INFO)
    logger.setLevel(numeric)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(numeric)
        handler.setFormatter(_JsonFormatter())
        logger.addHandler(handler)
        logger.propagate = False
    return logger
