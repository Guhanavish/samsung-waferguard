"""OpenAI / Anthropic / Gemini OpenAI-compatible LLMProvider with circuit breaker."""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel

from waferguard.config import Settings
from waferguard.core.decorators import circuit_breaker
from waferguard.core.protocols import LLMProvider, ProviderFactory
from waferguard.domain.schemas import LLMResult, Message, ToolSpec


@ProviderFactory.register("openai")
@ProviderFactory.register("anthropic")
class OpenAICompatibleProvider(LLMProvider):
    """Async HTTP provider for OpenAI, Anthropic proxy, Gemini, or local Ollama."""

    def __init__(self, settings: Settings) -> None:
        """Configure HTTP endpoint and API credentials from settings."""
        super().__init__(settings)
        self.base_url = os.getenv(
            "WAFERGUARD_LLM_BASE_URL", "https://api.openai.com/v1"
        ).rstrip("/")

    @circuit_breaker(failure_threshold=3, recovery_s=30.0)
    async def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        response_model: type[BaseModel] | None = None,
    ) -> LLMResult:
        """Invoke ``/chat/completions`` asynchronously under circuit-breaker protection."""
        import httpx

        headers = {"Content-Type": "application/json"}
        if self.settings.llm_api_key:
            headers["Authorization"] = f"Bearer {self.settings.llm_api_key}"

        payload: dict[str, Any] = {
            "model": self.settings.llm_model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
        }
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(
                f"{self.base_url}/chat/completions", headers=headers, json=payload
            )
            resp.raise_for_status()
            data = resp.json()
            text = str(data["choices"][0]["message"]["content"])
            return LLMResult(content=text, model=self.settings.llm_model)
