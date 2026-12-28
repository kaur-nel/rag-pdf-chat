"""Token and request counting in the providers."""
from types import SimpleNamespace

import pytest

from rag.llm.base import LLMPermanentError, LLMTransientError
from rag.llm.mock import MockLLM
from rag.llm.usage import UsageLog

from .test_llm_gemini import CFG, FakeAPIError, FakeClient, GeminiProvider


def meta(prompt=10, candidates=5, thoughts=None):
    return SimpleNamespace(
        prompt_token_count=prompt, candidates_token_count=candidates, thoughts_token_count=thoughts
    )


def provider(responses):
    """A Gemini provider whose fake client returns the given responses in order."""
    client = FakeClient([])
    client.models.generate_content = lambda **kwargs: _next(responses)
    return GeminiProvider("key", CFG, client=client, sleep=lambda _: None)


def _next(responses):
    item = responses.pop(0)
    if isinstance(item, Exception):
        raise item
    return item


# ---- UsageLog ----------------------------------------------------------------------------------

def test_a_new_log_is_empty_and_not_measured():
    log = UsageLog()
    assert (log.requests, log.failed, log.input_tokens, log.output_tokens) == (0, 0, 0, 0)
    assert not log.measured  # nothing was requested, so there is nothing to price


def test_record_adds_tokens_and_failures_count_as_requests_without_tokens():
    log = UsageLog()
    log.record(100, 20)
    log.record_failure()
    log.record(50, 5)
    assert (log.requests, log.failed) == (3, 1)
    assert (log.input_tokens, log.output_tokens) == (150, 25)
    assert log.measured


def test_a_success_without_token_counts_makes_the_log_unmeasured():
    log = UsageLog()
    log.record(100, 20)
    log.record(None, 7)
    log.record(3, None)
    assert log.unmeasured == 2
    assert (log.input_tokens, log.output_tokens) == (100, 20)  # half-known counts are not added
    assert not log.measured


def test_negative_token_counts_are_not_subtracted():
    log = UsageLog()
    log.record(-5, -1)
    assert (log.input_tokens, log.output_tokens) == (0, 0)


def test_since_returns_only_what_happened_after_the_snapshot():
    log = UsageLog()
    log.record(10, 1)
    before = log.snapshot()
    log.record(30, 4)
    log.record_failure()
    delta = log.since(before)
    assert (delta.requests, delta.failed, delta.input_tokens, delta.output_tokens) == (2, 1, 30, 4)
    log.record(1, 1)
    assert before.requests == 1  # the snapshot is a copy and does not move


# ---- Gemini provider ---------------------------------------------------------------------------

def test_generate_records_prompt_and_output_tokens():
    p = provider([SimpleNamespace(text="hi", usage_metadata=meta(120, 30))])
    p.generate("q")
    assert (p.usage.requests, p.usage.input_tokens, p.usage.output_tokens) == (1, 120, 30)
    assert p.usage.measured


def test_thinking_tokens_count_as_output():
    p = provider([SimpleNamespace(text="hi", usage_metadata=meta(10, 5, thoughts=40))])
    p.generate("q")
    assert p.usage.output_tokens == 45


def test_a_response_without_usage_metadata_is_unmeasured_not_zero():
    p = provider([SimpleNamespace(text="hi")])
    assert p.generate("q") == "hi"
    assert p.usage.unmeasured == 1
    assert not p.usage.measured


@pytest.mark.parametrize(
    "bad", [SimpleNamespace(), SimpleNamespace(prompt_token_count="7"),
            SimpleNamespace(prompt_token_count=7), SimpleNamespace(prompt_token_count=True,
                                                                    candidates_token_count=2)]
)
def test_odd_usage_metadata_is_unmeasured(bad):
    p = provider([SimpleNamespace(text="hi", usage_metadata=bad)])
    p.generate("q")
    assert p.usage.unmeasured == 1
    assert (p.usage.input_tokens, p.usage.output_tokens) == (0, 0)


def test_a_retried_request_counts_every_attempt():
    p = provider([FakeAPIError(429), SimpleNamespace(text="ok", usage_metadata=meta(8, 2))])
    assert p.generate("q") == "ok"
    assert (p.usage.requests, p.usage.failed) == (2, 1)
    assert (p.usage.input_tokens, p.usage.output_tokens) == (8, 2)
    assert p.usage.measured


def test_failures_and_empty_responses_are_counted_as_failed():
    p = provider([FakeAPIError(400)])
    with pytest.raises(LLMPermanentError):
        p.generate("q")
    p2 = provider([SimpleNamespace(text="", usage_metadata=meta())])
    with pytest.raises(LLMPermanentError):
        p2.generate("q")
    assert (p.usage.requests, p.usage.failed) == (1, 1)
    assert (p2.usage.requests, p2.usage.failed) == (1, 1)
    assert p2.usage.input_tokens == 0  # an empty answer is not priced as a success here


def test_exhausted_retries_count_every_attempt_as_failed():
    p = provider([FakeAPIError(503)] * 3)
    with pytest.raises(LLMTransientError):
        p.generate("q")
    assert (p.usage.requests, p.usage.failed) == (3, 3)


def test_an_empty_prompt_costs_no_request():
    p = provider([])
    with pytest.raises(ValueError):
        p.generate("  ")
    assert p.usage.requests == 0


def stream_provider(items):
    client = FakeClient([])
    client.models.generate_content_stream = lambda **kwargs: _next_stream(items)
    return GeminiProvider("key", CFG, client=client, sleep=lambda _: None)


def _next_stream(items):
    item = items.pop(0)
    if isinstance(item, Exception):
        raise item
    return iter(item)


def test_stream_uses_the_usage_from_the_last_chunk_that_has_it():
    chunks = [
        SimpleNamespace(text="a ", usage_metadata=None),
        SimpleNamespace(text="b", usage_metadata=meta(20, 3)),
        SimpleNamespace(text="", usage_metadata=meta(20, 6)),
    ]
    p = stream_provider([chunks])
    assert "".join(p.stream("q")) == "a b"
    assert (p.usage.requests, p.usage.input_tokens, p.usage.output_tokens) == (1, 20, 6)


def test_stream_without_any_usage_is_unmeasured():
    p = stream_provider([[SimpleNamespace(text="a")]])
    assert "".join(p.stream("q")) == "a"
    assert p.usage.unmeasured == 1


def test_a_stream_that_is_abandoned_or_breaks_counts_as_failed():
    p = stream_provider([[SimpleNamespace(text="a"), SimpleNamespace(text="b")]])
    gen = p.stream("q")
    next(gen)
    gen.close()
    assert (p.usage.requests, p.usage.failed) == (1, 1)

    class Broken:
        def __iter__(self):
            yield SimpleNamespace(text="a")
            raise FakeAPIError(400)

    p2 = stream_provider([])
    p2._client.models.generate_content_stream = lambda **kwargs: Broken()
    with pytest.raises(LLMPermanentError):
        list(p2.stream("q"))
    assert p2.usage.failed == 1


# ---- mock provider -----------------------------------------------------------------------------

def test_the_mock_counts_requests_but_has_no_tokens():
    llm = MockLLM(["a", RuntimeError("boom")])
    llm.generate("q")
    with pytest.raises(RuntimeError):
        llm.generate("q")
    "".join(llm.stream("q"))
    assert (llm.usage.requests, llm.usage.failed, llm.usage.unmeasured) == (3, 1, 2)
    assert not llm.usage.measured
