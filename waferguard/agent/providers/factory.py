"""Provider registration entrypoint re-exporting ``ProviderFactory``."""

from __future__ import annotations

from waferguard.agent.providers.local import LocalDeterministicProvider
from waferguard.agent.providers.openai_compat import OpenAICompatibleProvider
from waferguard.core.protocols import ProviderFactory

__all__ = ["LocalDeterministicProvider", "OpenAICompatibleProvider", "ProviderFactory"]
