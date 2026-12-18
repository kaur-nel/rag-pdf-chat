import threading
import time

import pytest

from rag.llm.ratelimit import RateLimiter


class FakeClock:
    def __init__(self):
        self.now = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def limiter(max_requests=3, per_seconds=60.0):
    clock = FakeClock()
    return RateLimiter(max_requests, per_seconds, clock=clock, sleep=clock.sleep), clock


def test_a_burst_up_to_the_limit_does_not_wait():
    rl, clock = limiter(3)
    assert [rl.acquire() for _ in range(3)] == [0.0, 0.0, 0.0]
    assert clock.sleeps == []


def test_the_next_request_waits_until_the_oldest_leaves_the_window():
    rl, clock = limiter(3, 60.0)
    for t in (0, 10, 20):
        clock.now = t
        rl.acquire()
    clock.now = 25
    assert rl.acquire() == 35.0           # the request made at t=0 leaves the window at t=60
    assert clock.now == 60.0
    assert rl.acquire() == 10.0           # now the t=10 request is the oldest: free at t=70
    assert clock.now == 70.0


def test_the_window_slides_so_a_quiet_spell_resets_the_burst():
    rl, clock = limiter(2, 60.0)
    rl.acquire()
    rl.acquire()
    clock.now = 61
    assert rl.acquire() == 0.0 and rl.acquire() == 0.0
    assert clock.sleeps == []


def test_a_sleep_that_returns_early_is_followed_by_another_wait():
    clock = FakeClock()
    calls = []

    def early_sleep(seconds):
        calls.append(seconds)
        clock.now += seconds / 2          # wakes up too soon the first time

    rl = RateLimiter(1, 10.0, clock=clock, sleep=early_sleep)
    rl.acquire()
    waited = rl.acquire()
    assert len(calls) > 1 and clock.now >= 10.0
    assert waited == pytest.approx(sum(calls))


def test_bad_settings_are_rejected():
    with pytest.raises(ValueError):
        RateLimiter(0)
    with pytest.raises(ValueError):
        RateLimiter(3, 0)


def test_threads_cannot_exceed_the_limit():
    window, n = 0.3, 3
    rl = RateLimiter(n, window)
    stamps: list[float] = []
    lock = threading.Lock()

    def worker():
        rl.acquire()
        with lock:
            stamps.append(time.monotonic())

    threads = [threading.Thread(target=worker) for _ in range(9)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    stamps.sort()
    assert len(stamps) == 9
    # any n+1 consecutive requests span at least one full window (small timer tolerance)
    for i in range(len(stamps) - n):
        assert stamps[i + n] - stamps[i] >= window - 0.05