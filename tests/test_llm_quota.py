import pytest
from google.genai import errors as genai_errors

from rag.config import LLMConfig
from rag.llm.base import LLMPermanentError, LLMQuotaExhaustedError, LLMTransientError
from rag.llm.gemini import GeminiProvider
from rag.llm.retry import call_with_backoff

from .test_llm_gemini import FakeClient

CFG = LLMConfig(
    provider="gemini", model="test-model", max_output_tokens=50,
    temperature=0.1, max_retries=2, timeout_seconds=5,
)
DAILY = "GenerateRequestsPerDayPerProjectPerModel-FreeTier"
MINUTE = "GenerateRequestsPerMinutePerProjectPerModel-FreeTier"
TOKENS_MINUTE = "GenerateContentInputTokensPerModelPerMinute-FreeTier"


def body(*quota_ids: str, code: int = 429) -> dict:
    details: list[dict] = [{"@type": "type.googleapis.com/google.rpc.Help", "links": []}]
    if quota_ids:
        details.insert(0, {
            "@type": "type.googleapis.com/google.rpc.QuotaFailure",
            "violations": [{"quotaId": q, "quotaValue": "20"} for q in quota_ids],
        })
    details.append({"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "16s"})
    return {"error": {"code": code, "message": "You exceeded your current quota",
                      "status": "RESOURCE_EXHAUSTED", "details": details}}


def err(*quota_ids: str, code: int = 429) -> genai_errors.APIError:
    return genai_errors.APIError(code, body(*quota_ids, code=code))


def provider(items):
    client = FakeClient(items)
    return GeminiProvider("key", CFG, client=client, sleep=lambda _: None), client


def test_a_daily_429_is_not_retried_and_says_when_it_resets():
    p, client = provider([err(DAILY), "never used"])
    with pytest.raises(LLMQuotaExhaustedError) as info:
        p.generate("q")
    assert len(client.models.calls) == 1
    assert isinstance(info.value, LLMPermanentError)
    assert "midnight Pacific" in str(info.value) and DAILY in str(info.value)


def test_a_daily_429_before_the_first_stream_chunk_is_not_retried():
    p, client = provider([err(DAILY), ["never used"]])
    with pytest.raises(LLMQuotaExhaustedError):
        list(p.stream("q"))
    assert len(client.models.calls) == 1


def test_a_per_minute_429_is_still_retried():
    p, client = provider([err(MINUTE), "ok"])
    assert p.generate("q") == "ok"
    assert len(client.models.calls) == 2


def test_a_body_with_both_minute_and_daily_violations_counts_as_daily():
    p, client = provider([err(TOKENS_MINUTE, DAILY), "never used"])
    with pytest.raises(LLMQuotaExhaustedError):
        p.generate("q")
    assert len(client.models.calls) == 1


def test_minute_limit_then_daily_limit_retries_once_then_gives_up():
    p, client = provider([err(MINUTE), err(DAILY), "never used"])
    with pytest.raises(LLMQuotaExhaustedError):
        p.generate("q")
    assert len(client.models.calls) == 2


@pytest.mark.parametrize(
    "response_json",
    [
        {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED"}},   # no details at all
        {"error": {"code": 429, "details": "oops"}},                # details not a list
        {"error": {"code": 429, "details": [None, 5, {"violations": "x"}]}},
        {"error": {"code": 429, "details": [{"violations": [{"quotaId": 7}, "x"]}]}},
        "not a dict",
    ],
)
def test_a_429_without_a_readable_daily_quota_stays_transient(response_json):
    p, client = provider([genai_errors.APIError(429, response_json)] * 3)
    with pytest.raises(LLMTransientError) as info:
        p.generate("q")
    assert not isinstance(info.value, LLMQuotaExhaustedError)
    assert len(client.models.calls) == 3  # first try plus max_retries=2


def test_only_a_429_can_be_a_daily_quota_error():
    p, client = provider([err(DAILY, code=400)])
    with pytest.raises(LLMPermanentError) as info:
        p.generate("q")
    assert not isinstance(info.value, LLMQuotaExhaustedError)
    assert len(client.models.calls) == 1


def test_backoff_never_retries_a_quota_error():
    calls = []

    def func():
        calls.append(1)
        raise LLMQuotaExhaustedError("used up")

    with pytest.raises(LLMQuotaExhaustedError):
        call_with_backoff(func, max_retries=5, sleep=lambda _: None)
    assert len(calls) == 1