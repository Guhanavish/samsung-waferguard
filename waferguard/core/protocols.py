"""Core Protocol interfaces, LLMProvider ABC, and ProviderFactory (PRD Section 6.2)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from datetime import datetime, timedelta
from typing import Any, ClassVar, Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt
import pandas as pd
from pydantic import BaseModel

from waferguard.config import Settings
from waferguard.domain.descriptors import CohortStats, VisionSignature
from waferguard.domain.schemas import LLMResult, Message, SOPChunk, ToolSpec


@runtime_checkable
class FeatureExtractor(Protocol):
    """Strategy interface for wafer-map feature extractors (Section 6.2)."""

    name: str

    def extract(self, maps: npt.NDArray[np.uint8]) -> pd.DataFrame:
        """Transform ``[n, 3, 64, 64]`` uint8 wafer maps into feature rows."""
        ...


@runtime_checkable
class TelemetryStore(Protocol):
    """Async interface for chamber cohort telemetry lookups."""

    async def cohort(
        self,
        chamber_id: str,
        center_ts: datetime,
        window: timedelta,
    ) -> CohortStats:
        """Compute cohort yield and sensor drift stats over ``+-window``."""
        ...


@runtime_checkable
class VisionModel(Protocol):
    """Interface for batched WaferNet-Hybrid inference."""

    def analyze(self, batch: Any) -> list[VisionSignature]:
        """Analyze a ``[B, 3, 64, 64]`` tensor batch."""
        ...


@runtime_checkable
class Retriever(Protocol):
    """Interface for hybrid SOP + 8D retrieval."""

    async def search(
        self,
        query: str,
        module: str | None = None,
        k: int = 4,
    ) -> list[SOPChunk]:
        """Retrieve top-k SOP/8D sections."""
        ...


class LLMProvider(ABC):
    """Abstract base class for swappable LLM providers (OpenAI, Anthropic, local)."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    @abstractmethod
    async def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        response_model: type[BaseModel] | None = None,
    ) -> LLMResult:
        """Complete a chat prompt with optional tool specs and response schema."""


class ProviderFactory:
    """Registry-based factory instantiating ``LLMProvider`` subclasses by config key."""

    _registry: ClassVar[dict[str, type[LLMProvider]]] = {}

    @classmethod
    def register(cls, key: str) -> Callable[[type[LLMProvider]], type[LLMProvider]]:
        """Class decorator registering an ``LLMProvider`` implementation under ``key``."""

        def _decorator(provider_cls: type[LLMProvider]) -> type[LLMProvider]:
            cls._registry[key.lower()] = provider_cls
            return provider_cls

        return _decorator

    @classmethod
    def create(cls, settings: Settings) -> LLMProvider:
        """Instantiate the configured ``LLMProvider``."""
        key = settings.llm_provider.lower()
        if key not in cls._registry:
            available = ", ".join(sorted(cls._registry)) or "<none>"
            raise KeyError(f"Unknown LLM provider '{key}'. Registered: {available}")
        return cls._registry[key](settings)
