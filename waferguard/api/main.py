"""Async FastAPI application with lifespan process pool and audit verification (Week 4)."""

from __future__ import annotations

from collections.abc import AsyncIterator
from concurrent.futures import ProcessPoolExecutor
from contextlib import asynccontextmanager

from fastapi import FastAPI

from waferguard.api.deps import AppContainer, build_container
from waferguard.api.routes import router
from waferguard.core.logging import get_logger

logger = get_logger(__name__)


def create_app(container_override: AppContainer | None = None) -> FastAPI:
    """Create and configure the Samsung WaferGuard FastAPI triage application."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        container = container_override if container_override is not None else build_container()
        app.state.container = container
        app.state.process_pool = ProcessPoolExecutor(max_workers=2)
        chain_ok = container.audit_log.verify_chain()
        logger.info(
            "WaferGuard API started | model=%s | sop_sections=%d | audit_chain_valid=%s",
            container.vision_engine.model_version,
            len(container.retriever.index.chunks),
            chain_ok,
        )
        yield
        app.state.process_pool.shutdown(wait=False)
        logger.info("WaferGuard API shut down")

    app = FastAPI(
        title="Samsung WaferGuard Triage API",
        version="1.0.0",
        description="Wafer-Map Vision Anomaly Engine & Hypothesis-Testing Fab Investigation Agent",
        lifespan=lifespan,
    )
    app.include_router(router)
    return app


app = create_app()
