"""
Abstract base class for LLM providers.
"""

from __future__ import annotations

import abc
import logging
from typing import Optional

logger = logging.getLogger(__name__)


class LLMProvider(abc.ABC):
    """Interface all LLM backends must implement."""

    name: str = "base"

    def __init__(self, config: dict):
        self.config = config
        self.enabled = config.get("enabled", True)
        self.model = config.get("model", "")
        self.temperature = config.get("temperature", 0.3)
        self.max_tokens = config.get("max_tokens", 8192)

    @abc.abstractmethod
    async def generate(self, prompt: str, system: str = "") -> Optional[str]:
        """Generate text from a prompt. Returns None on failure."""
        ...

    @abc.abstractmethod
    async def health_check(self) -> bool:
        """Check if the provider is available and responsive."""
        ...

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(model={self.model}, enabled={self.enabled})"
