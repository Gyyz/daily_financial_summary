"""
LLM Chain — tries multiple backends in order until one succeeds.
Implements the Ollama → Claude → OpenAI fallback strategy.
"""

from __future__ import annotations

import logging
from typing import Optional

from providers.llm.base import LLMProvider
from providers.llm.ollama import OllamaProvider
from providers.llm.claude import ClaudeProvider
from providers.llm.openai_provider import OpenAIProvider

logger = logging.getLogger(__name__)

# Registry of known provider types
PROVIDER_REGISTRY: dict[str, type[LLMProvider]] = {
    "ollama": OllamaProvider,
    "claude": ClaudeProvider,
    "openai": OpenAIProvider,
}


class LLMChain:
    """Sequential fallback chain for LLM generation.

    Tries each enabled backend in order. On failure, falls through
    to the next backend. Logs which backend was used.

    Usage:
        chain = LLMChain.from_config(config["summarization"]["backends"])
        result = await chain.generate("Summarize this...")
    """

    def __init__(self, providers: list[LLMProvider]):
        self.providers = [p for p in providers if p.enabled]
        if not self.providers:
            logger.warning("LLMChain: No enabled providers! Check your config.")

    @classmethod
    def from_config(cls, backends_config: list[dict]) -> "LLMChain":
        """Build chain from config list.

        Example config:
            backends:
              - type: ollama
                enabled: true
                model: qwen2.5:14b
                base_url: http://localhost:11434
              - type: claude
                enabled: true
                model: claude-sonnet-4-20250514
              - type: openai
                enabled: false
        """
        providers = []
        for backend in backends_config:
            btype = backend.get("type", "")
            provider_cls = PROVIDER_REGISTRY.get(btype)
            if provider_cls is None:
                logger.warning(f"Unknown LLM provider type: {btype}, skipping")
                continue
            providers.append(provider_cls(backend))
        return cls(providers)

    @classmethod
    def from_legacy_config(cls, config: dict) -> "LLMChain":
        """Build chain from old-style flat summarization config.

        Supports the original config format for backward compatibility:
            summarization:
                provider: ollama
                model: qwen2.5:14b
                base_url: http://localhost:11434
                openai_base_url: ...
                openai_api_key: ...
        """
        providers = []

        # Primary: Ollama
        if config.get("provider") == "ollama":
            providers.append(OllamaProvider({
                "enabled": True,
                "model": config.get("model", "qwen2.5:14b"),
                "base_url": config.get("base_url", "http://localhost:11434"),
                "temperature": config.get("temperature", 0.3),
                "max_tokens": config.get("max_tokens", 8192),
            }))

        # Fallback: Claude (if API key in env)
        import os
        if os.environ.get("ANTHROPIC_API_KEY"):
            providers.append(ClaudeProvider({
                "enabled": True,
                "model": "claude-sonnet-4-20250514",
                "temperature": config.get("temperature", 0.3),
                "max_tokens": config.get("max_tokens", 8192),
            }))

        # Fallback: OpenAI
        if config.get("openai_base_url") and config.get("openai_api_key"):
            providers.append(OpenAIProvider({
                "enabled": True,
                "model": config.get("openai_model", "gpt-4o"),
                "base_url": config.get("openai_base_url"),
                "api_key": config.get("openai_api_key"),
                "temperature": config.get("temperature", 0.3),
                "max_tokens": config.get("max_tokens", 8192),
            }))
        elif config.get("provider") == "openai":
            providers.append(OpenAIProvider({
                "enabled": True,
                "model": config.get("openai_model", "gpt-4o"),
                "base_url": config.get("openai_base_url", ""),
                "api_key": config.get("openai_api_key", ""),
                "temperature": config.get("temperature", 0.3),
                "max_tokens": config.get("max_tokens", 8192),
            }))

        return cls(providers)

    async def generate(self, prompt: str, system: str = "") -> Optional[str]:
        """Try each provider in order until one succeeds."""
        if not self.providers:
            logger.error("No LLM providers configured!")
            return None

        errors = []
        for provider in self.providers:
            logger.debug(f"Trying LLM backend: {provider.name} ({provider.model})")
            try:
                result = await provider.generate(prompt, system)
                if result:
                    return result
                else:
                    errors.append(f"{provider.name}: returned empty")
            except Exception as e:
                errors.append(f"{provider.name}: {e}")
                logger.warning(f"[LLMChain] {provider.name} failed: {e}")

        logger.error(
            f"All LLM backends failed! Tried: {', '.join(p.name for p in self.providers)}\n"
            f"Errors: {errors}"
        )
        return None

    async def health_check(self) -> dict[str, bool]:
        """Check health of all providers."""
        results = {}
        for provider in self.providers:
            results[provider.name] = await provider.health_check()
        return results

    def __repr__(self) -> str:
        names = " → ".join(f"{p.name}({p.model})" for p in self.providers)
        return f"LLMChain[{names}]"
