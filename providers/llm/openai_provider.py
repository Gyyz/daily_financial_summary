"""
OpenAI / OpenAI-compatible LLM provider.
Works with OpenAI, Azure OpenAI, vLLM, LiteLLM, etc.
"""

from __future__ import annotations

import logging
import os
from typing import Optional

from providers.llm.base import LLMProvider

logger = logging.getLogger(__name__)


class OpenAIProvider(LLMProvider):
    name = "openai"

    def __init__(self, config: dict):
        super().__init__(config)
        self.api_key = config.get("api_key") or os.environ.get("OPENAI_API_KEY", "")
        self.base_url = config.get("base_url", "")  # Empty = official OpenAI
        if not self.model:
            self.model = "gpt-4o"

    async def generate(self, prompt: str, system: str = "") -> Optional[str]:
        if not self.api_key:
            logger.warning("[OpenAI] No API key set (OPENAI_API_KEY or config)")
            return None

        try:
            from openai import AsyncOpenAI

            kwargs = {"api_key": self.api_key}
            if self.base_url:
                kwargs["base_url"] = self.base_url

            client = AsyncOpenAI(**kwargs)

            messages = []
            if system:
                messages.append({"role": "system", "content": system})
            messages.append({"role": "user", "content": prompt})

            response = await client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            text = response.choices[0].message.content
            if text:
                logger.info(f"[OpenAI] Generated {len(text)} chars with {self.model}")
            return text or None

        except ImportError:
            logger.error("[OpenAI] `openai` package not installed. Run: pip install openai")
            return None
        except Exception as e:
            logger.error(f"[OpenAI] Generation failed: {e}")
            return None

    async def health_check(self) -> bool:
        return bool(self.api_key)
