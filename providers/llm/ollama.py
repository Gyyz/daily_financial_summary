"""
Ollama LLM provider — local inference via Ollama API.

Uses the /api/chat endpoint which properly handles thinking models
(qwen3, qwq, deepseek-r1, etc.) by separating thinking content
from the actual response.
"""

from __future__ import annotations

import logging
import re
from typing import Optional

import httpx

from providers.llm.base import LLMProvider

logger = logging.getLogger(__name__)

# Regex to strip <think>...</think> blocks if they leak into content
_THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


class OllamaProvider(LLMProvider):
    name = "ollama"

    def __init__(self, config: dict):
        super().__init__(config)
        self.base_url = config.get("base_url", "http://localhost:11434")

    async def generate(self, prompt: str, system: str = "") -> Optional[str]:
        try:
            # Build messages list for the chat endpoint
            messages = []
            if system:
                messages.append({"role": "system", "content": system})
            messages.append({"role": "user", "content": prompt})

            payload: dict = {
                "model": self.model,
                "messages": messages,
                "stream": False,
                # Disable thinking to ensure all num_predict tokens go to
                # the actual response.  With think=True, the model may
                # exhaust the entire token budget on thinking, leaving
                # the response empty.
                "think": False,
                "options": {
                    "temperature": self.temperature,
                    "num_predict": self.max_tokens,
                },
            }

            # Generous timeout for large models with long prompts.
            timeout = httpx.Timeout(timeout=600.0, connect=30.0)
            async with httpx.AsyncClient(timeout=timeout) as client:
                response = await client.post(
                    f"{self.base_url}/api/chat",
                    json=payload,
                )
                response.raise_for_status()
                data = response.json()

                # Extract content from the message object
                message = data.get("message", {})
                result = message.get("content", "")
                thinking = message.get("thinking", "")

                if thinking:
                    logger.info(f"[Ollama] Model produced {len(thinking)} chars of thinking")

                # Safety: strip any inline <think> tags that leaked into content
                if result:
                    result = _THINK_RE.sub("", result).strip()

                if result:
                    logger.info(f"[Ollama] Generated {len(result)} chars with {self.model}")
                else:
                    logger.warning(
                        f"[Ollama] Empty response "
                        f"(content={len(message.get('content', ''))}, "
                        f"thinking={len(thinking)})"
                    )

                return result or None

        except httpx.ConnectError:
            logger.warning("[Ollama] Cannot connect — is `ollama serve` running?")
            return None
        except httpx.ReadTimeout:
            logger.error(
                "[Ollama] Request timed out (600s) — "
                "consider using a smaller/faster model"
            )
            return None
        except Exception as e:
            logger.error(f"[Ollama] Generation failed: {e}")
            return None

    async def health_check(self) -> bool:
        try:
            async with httpx.AsyncClient(timeout=5) as client:
                resp = await client.get(f"{self.base_url}/api/tags")
                return resp.status_code == 200
        except Exception:
            return False
