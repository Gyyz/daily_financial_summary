"""
Async HTTP client with proxy support, retry, and timeout management.
Central network abstraction — all outbound HTTP goes through here.
"""

from __future__ import annotations

import logging
import os
from typing import Optional

import httpx

from core.retry import retry_async

logger = logging.getLogger(__name__)


class HTTPClient:
    """Async HTTP client with proxy/retry/timeout built in."""

    def __init__(
        self,
        proxy: str | None = None,
        timeout: float = 30.0,
        max_retries: int = 3,
    ):
        # Proxy precedence: explicit > config > env
        self.proxy = proxy or os.environ.get("HTTPS_PROXY") or os.environ.get("HTTP_PROXY")
        self.timeout = timeout
        self.max_retries = max_retries
        self._client: Optional[httpx.AsyncClient] = None

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                proxy=self.proxy,
                timeout=httpx.Timeout(self.timeout, connect=10.0),
                follow_redirects=True,
                limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
            )
        return self._client

    async def get(self, url: str, **kwargs) -> httpx.Response:
        """GET with retry."""
        client = await self._get_client()
        return await self._request_with_retry(client, "GET", url, **kwargs)

    async def post(self, url: str, **kwargs) -> httpx.Response:
        """POST with retry."""
        client = await self._get_client()
        return await self._request_with_retry(client, "POST", url, **kwargs)

    @retry_async(max_attempts=3, backoff_factor=2.0)
    async def _request_with_retry(
        self, client: httpx.AsyncClient, method: str, url: str, **kwargs
    ) -> httpx.Response:
        response = await client.request(method, url, **kwargs)
        # Treat 5xx as transient
        if response.status_code >= 500:
            raise httpx.TransportError(
                f"Server error {response.status_code} for {url}"
            )
        return response

    async def close(self) -> None:
        if self._client and not self._client.is_closed:
            await self._client.close()
            self._client = None

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        await self.close()


def get_proxy_env() -> dict[str, str]:
    """Build proxy environment dict for subprocess calls (yt-dlp)."""
    env = dict(os.environ)
    # Ensure yt-dlp inherits proxy settings
    for key in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY"):
        val = os.environ.get(key)
        if val:
            env[key] = val
    return env


def get_proxy_url() -> str | None:
    """Get the configured proxy URL from env."""
    return (
        os.environ.get("HTTPS_PROXY")
        or os.environ.get("HTTP_PROXY")
        or os.environ.get("ALL_PROXY")
    )
