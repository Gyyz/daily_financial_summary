"""
Anthropic Claude LLM provider.
"""

from __future__ import annotations

import logging
import os
from typing import Optional

from providers.llm.base import LLMProvider

logger = logging.getLogger(__name__)


class ClaudeProvider(LLMProvider):
    name = "claude"

    def __init__(self, config: dict):
        super().__init__(config)
        self.api_key = config.get("api_key") or os.environ.get("ANTHROPIC_API_KEY", "")
        if not self.model:
            self.model = "claude-sonnet-4-20250514"

    async def generate(self, prompt: str, system: str = "") -> Optional[str]:
        if not self.api_key:
            logger.warning("[Claude] No API key set (ANTHROPIC_API_KEY or config)")
            return None

        try:
            import anthropic

            client = anthropic.AsyncAnthropic(api_key=self.api_key)
            messages = [{"role": "user", "content": prompt}]

            kwargs: dict = {
                "model": self.model,
                "max_tokens": self.max_tokens,
                "messages": messages,
                "temperature": self.temperature,
            }
            if system:
                kwargs["system"] = system

            response = await client.messages.create(**kwargs)
            text = response.content[0].text
            if text:
                logger.info(f"[Claude] Generated {len(text)} chars with {self.model}")
            return text or None

        except ImportError:
            logger.error("[Claude] `anthropic` package not installed. Run: pip install anthropic")
            return None
        except Exception as e:
            logger.error(f"[Claude] Generation failed: {e}")
            return None

    async def health_check(self) -> bool:
        return bool(self.api_key)
