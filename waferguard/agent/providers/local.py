"""Deterministic local LLMProvider registered via ProviderFactory (CI & offline eval)."""

from __future__ import annotations

import json
from collections.abc import Sequence

from pydantic import BaseModel

from waferguard.config import Settings
from waferguard.core.decorators import circuit_breaker
from waferguard.core.protocols import LLMProvider, ProviderFactory
from waferguard.domain.schemas import LLMResult, Message, ToolSpec


@ProviderFactory.register("local")
class LocalDeterministicProvider(LLMProvider):
    """Offline ``LLMProvider`` for deterministic unit tests and zero-key evaluation."""

    def __init__(self, settings: Settings, fail_mode: bool = False) -> None:
        """Initialize provider; set ``fail_mode=True`` to simulate LLM outage drills."""
        super().__init__(settings)
        self.fail_mode = fail_mode

    @circuit_breaker(failure_threshold=3, recovery_s=30.0)
    async def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        response_model: type[BaseModel] | None = None,
    ) -> LLMResult:
        """Return grounded deterministic response or raise ``TimeoutError`` when failing."""
        if self.fail_mode:
            raise TimeoutError("Simulated LLM provider outage")
        return LLMResult(
            content=json.dumps({"status": "ok", "mode": "local_deterministic"}),
            model="local-deterministic",
        )
