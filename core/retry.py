"""
Retry utilities with exponential backoff.
"""

from __future__ import annotations

import asyncio
import functools
import logging
import random
from typing import Callable, Type

logger = logging.getLogger(__name__)

# Errors that are worth retrying
TRANSIENT_EXCEPTIONS: tuple[Type[Exception], ...] = (
    ConnectionError,
    TimeoutError,
    OSError,
)

try:
    import httpx
    TRANSIENT_EXCEPTIONS = (*TRANSIENT_EXCEPTIONS, httpx.TransportError, httpx.TimeoutException)
except ImportError:
    pass


def retry_async(
    max_attempts: int = 3,
    backoff_factor: float = 2.0,
    jitter: bool = True,
    retry_on: tuple[Type[Exception], ...] | None = None,
    on_retry: Callable | None = None,
):
    """Decorator for async functions with exponential backoff retry.

    Args:
        max_attempts: Maximum number of attempts (including first try).
        backoff_factor: Multiplier for delay between retries.
        jitter: Add random jitter to prevent thundering herd.
        retry_on: Tuple of exception types to retry on. Defaults to TRANSIENT_EXCEPTIONS.
        on_retry: Optional callback(attempt, exception, delay) called before each retry.
    """
    if retry_on is None:
        retry_on = TRANSIENT_EXCEPTIONS

    def decorator(func):
        @functools.wraps(func)
        async def wrapper(*args, **kwargs):
            last_exception = None
            for attempt in range(1, max_attempts + 1):
                try:
                    return await func(*args, **kwargs)
                except retry_on as e:
                    last_exception = e
                    if attempt == max_attempts:
                        logger.error(
                            f"[{func.__name__}] Failed after {max_attempts} attempts: {e}"
                        )
                        raise
                    delay = backoff_factor ** (attempt - 1)
                    if jitter:
                        delay *= 0.5 + random.random()
                    if on_retry:
                        on_retry(attempt, e, delay)
                    logger.warning(
                        f"[{func.__name__}] Attempt {attempt}/{max_attempts} failed: {e}. "
                        f"Retrying in {delay:.1f}s..."
                    )
                    await asyncio.sleep(delay)
            raise last_exception  # Should never reach here
        return wrapper
    return decorator


def retry_sync(
    max_attempts: int = 3,
    backoff_factor: float = 2.0,
    retry_on: tuple[Type[Exception], ...] | None = None,
):
    """Synchronous retry decorator for non-async functions."""
    import time

    if retry_on is None:
        retry_on = TRANSIENT_EXCEPTIONS

    def decorator(func):
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            last_exception = None
            for attempt in range(1, max_attempts + 1):
                try:
                    return func(*args, **kwargs)
                except retry_on as e:
                    last_exception = e
                    if attempt == max_attempts:
                        raise
                    delay = backoff_factor ** (attempt - 1)
                    delay *= 0.5 + random.random()
                    logger.warning(
                        f"[{func.__name__}] Attempt {attempt}/{max_attempts} failed: {e}. "
                        f"Retrying in {delay:.1f}s..."
                    )
                    time.sleep(delay)
            raise last_exception
        return wrapper
    return decorator
