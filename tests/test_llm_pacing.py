import pytest
from pydantic import ValidationError

from rag.config import LLMConfig, load_config
from rag.llm.gemini import GeminiProvider
from rag.llm.ratelimit import RateLimiter

from .test_llm_gemini import CFG, FakeAPIError, FakeClient
from .test_ratelimit import FakeClock


def paced(items, max_requests=2):
    clock = FakeClock()
    limiter = RateLimiter(max_requests, 60.0, clock=clock, sleep=clock.sleep)
    provider = GeminiProvider(
        "key", CFG, client=FakeClient(items), sleep=lambda _: None, limiter=limiter
    )
    return provider, clock


def test_generate_waits_once_the_per_minute_budget_is_spent():
    p, clock = paced(["a", "b", "c"], max_requests=2)
    assert [p.generate("q") for _ in range(3)] == ["a", "b", "c"]
    assert clock.sleeps == [60.0]         # only the third call had to wait


def test_a_retry_counts_against_the_budget():
    p, clock = paced([FakeAPIError(503), "ok"], max_requests=1)
    assert p.generate("q") == "ok"
    assert clock.sleeps == [60.0]         # the retry was a second request in the same minute


def test_each_stream_start_is_paced():
    p, clock = paced([["x"], ["y"]], max_requests=1)
    assert list(p.stream("q")) == ["x"]
    assert list(p.stream("q")) == ["y"]
    assert clock.sleeps == [60.0]


def test_an_invalid_prompt_does_not_use_up_the_budget():
    p, clock = paced(["ok"], max_requests=1)
    with pytest.raises(ValueError):
        p.generate("   ")
    assert p.generate("q") == "ok"
    assert clock.sleeps == []


def test_the_default_limiter_follows_the_config():
    cfg = CFG.model_copy(update={"requests_per_minute": 7})
    p = GeminiProvider("key", cfg, client=FakeClient([]))
    assert (p.limiter.max_requests, p.limiter.per_seconds) == (7, 60.0)


def test_config_default_yaml_value_and_validation():
    assert load_config().llm.requests_per_minute == 10
    base = CFG.model_dump()
    assert LLMConfig(**{k: v for k, v in base.items() if k != "requests_per_minute"}
                     ).requests_per_minute == 10
    with pytest.raises(ValidationError):
        LLMConfig(**{**base, "requests_per_minute": 0})