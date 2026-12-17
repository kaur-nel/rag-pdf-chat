"""Exponential backoff with jitter for transient LLM errors."""
from __future__ import annotations

import logging
import random
import time
from collections.abc import Callable, Iterator
from typing import TypeVar

from rag.llm.base import LLMTransientError

logger = logging.getLogger(__name__)
T = TypeVar("T")


def _delay(attempt: int, base_delay: float, max_delay: float) -> float:
    return min(max_delay, base_delay * 2**attempt) * (0.5 + random.random() / 2)


def call_with_backoff(
    func: Callable[[], T],
    *,
    max_retries: int,
    base_delay: float = 1.0,
    max_delay: float = 30.0,
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    """Call func, retrying only LLMTransientError up to max_retries times."""
    attempt = 0
    while True:
        try:
            return func()
        except LLMTransientError as exc:
            if attempt >= max_retries:
                raise
            delay = _delay(attempt, base_delay, max_delay)
            logger.warning(
                "Transient LLM error (%s); retry %d/%d in %.1fs",
                exc, attempt + 1, max_retries, delay,
            )
            sleep(delay)
            attempt += 1


def stream_with_backoff(
    make_stream: Callable[[], Iterator[str]],
    *,
    max_retries: int,
    base_delay: float = 1.0,
    max_delay: float = 30.0,
    sleep: Callable[[float], None] = time.sleep,
) -> Iterator[str]:
    """Stream chunks, retrying only if the failure happens before the first chunk."""
    attempt = 0
    while True:
        yielded = False
        try:
            for chunk in make_stream():
                yielded = True
                yield chunk
            return
        except LLMTransientError as exc:
            if yielded or attempt >= max_retries:
                raise
            delay = _delay(attempt, base_delay, max_delay)
            logger.warning(
                "Transient LLM error before first chunk (%s); retry %d/%d in %.1fs",
                exc, attempt + 1, max_retries, delay,
            )
            sleep(delay)
            attempt += 1