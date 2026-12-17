import pytest

from rag.llm.base import LLMPermanentError, LLMTransientError
from rag.llm.retry import call_with_backoff, stream_with_backoff


def test_retries_then_succeeds():
    attempts = {"n": 0}
    sleeps: list[float] = []

    def flaky():
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise LLMTransientError("429")
        return "ok"

    assert call_with_backoff(flaky, max_retries=3, sleep=sleeps.append) == "ok"
    assert attempts["n"] == 3
    assert len(sleeps) == 2


def test_gives_up_after_max_retries():
    attempts = {"n": 0}

    def always_fails():
        attempts["n"] += 1
        raise LLMTransientError("503")

    with pytest.raises(LLMTransientError):
        call_with_backoff(always_fails, max_retries=2, sleep=lambda _: None)
    assert attempts["n"] == 3


def test_permanent_error_not_retried():
    attempts = {"n": 0}

    def bad():
        attempts["n"] += 1
        raise LLMPermanentError("400")

    with pytest.raises(LLMPermanentError):
        call_with_backoff(bad, max_retries=3, sleep=lambda _: None)
    assert attempts["n"] == 1


def test_stream_retries_before_first_chunk():
    attempts = {"n": 0}

    def make():
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise LLMTransientError("429")
        yield "a"
        yield "b"

    out = list(stream_with_backoff(make, max_retries=2, sleep=lambda _: None))
    assert out == ["a", "b"]


def test_stream_not_retried_after_first_chunk():
    attempts = {"n": 0}

    def make():
        attempts["n"] += 1
        yield "a"
        raise LLMTransientError("dropped")

    gen = stream_with_backoff(make, max_retries=3, sleep=lambda _: None)
    assert next(gen) == "a"
    with pytest.raises(LLMTransientError):
        next(gen)
    assert attempts["n"] == 1