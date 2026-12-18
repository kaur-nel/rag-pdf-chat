"""A sliding-window rate limiter: at most N requests in any window of W seconds.

Provider quotas are counted per window, so a limiter with the same shape never lets a burst
trip them, and a single request after a quiet spell waits 0 seconds.
"""
from __future__ import annotations

import logging
import threading
import time
from collections import deque
from collections.abc import Callable

logger = logging.getLogger(__name__)


class RateLimiter:
    def __init__(
        self,
        max_requests: int,
        per_seconds: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if max_requests < 1:
            raise ValueError("max_requests must be at least 1")
        if per_seconds <= 0:
            raise ValueError("per_seconds must be positive")
        self.max_requests = max_requests
        self.per_seconds = per_seconds
        self._clock = clock
        self._sleep = sleep
        self._starts: deque[float] = deque()
        self._lock = threading.Lock()

    def acquire(self) -> float:
        """Block until a request may start, record it, and return the seconds spent waiting."""
        waited = 0.0
        while True:
            with self._lock:
                now = self._clock()
                while self._starts and now - self._starts[0] >= self.per_seconds:
                    self._starts.popleft()
                if len(self._starts) < self.max_requests:
                    self._starts.append(now)
                    return waited
                delay = self._starts[0] + self.per_seconds - now
            if waited == 0.0 and delay >= 0.5:
                logger.info(
                    "Pacing: waiting %.1f s to stay under %d requests per %.0f s",
                    delay, self.max_requests, self.per_seconds,
                )
            # the sleep happens outside the lock, so other threads can queue up meanwhile
            self._sleep(delay)
            waited += delay