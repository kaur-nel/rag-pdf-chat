from types import SimpleNamespace

import httpx
import pytest
from google.genai import errors as genai_errors

from rag.config import LLMConfig
from rag.llm.base import LLMPermanentError, LLMTransientError
from rag.llm.gemini import GeminiProvider


class FakeAPIError(genai_errors.APIError):
    """APIError stand-in that does not depend on the SDK constructor signature."""

    def __init__(self, code: int):
        Exception.__init__(self, f"fake error {code}")
        self.code = code


class FakeModels:
    def __init__(self, items):
        self.items = list(items)
        self.calls = []

    def generate_content(self, *, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        item = self.items.pop(0)
        if isinstance(item, Exception):
            raise item
        return SimpleNamespace(text=item)

    def generate_content_stream(self, *, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        item = self.items.pop(0)
        if isinstance(item, Exception):
            raise item
        return iter([SimpleNamespace(text=t) for t in item])


class FakeClient:
    def __init__(self, items):
        self.models = FakeModels(items)


CFG = LLMConfig(
    provider="gemini", model="test-model", max_output_tokens=50,
    temperature=0.1, max_retries=2, timeout_seconds=5,
)


def _provider(items):
    client = FakeClient(items)
    return GeminiProvider("key", CFG, client=client, sleep=lambda _: None), client


def test_generate_returns_text_and_passes_settings():
    provider, client = _provider(["hello"])
    assert provider.generate("q", system="be brief") == "hello"
    call = client.models.calls[0]
    assert call["model"] == "test-model"
    assert call["config"].system_instruction == "be brief"
    assert call["config"].max_output_tokens == 50


def test_retries_on_429_then_succeeds():
    provider, client = _provider([FakeAPIError(429), "ok"])
    assert provider.generate("q") == "ok"
    assert len(client.models.calls) == 2


def test_retries_exhausted_raises_transient():
    provider, client = _provider([FakeAPIError(503)] * 3)
    with pytest.raises(LLMTransientError):
        provider.generate("q")
    assert len(client.models.calls) == 3


def test_400_is_permanent_and_not_retried():
    provider, client = _provider([FakeAPIError(400)])
    with pytest.raises(LLMPermanentError):
        provider.generate("q")
    assert len(client.models.calls) == 1


def test_network_error_is_retried():
    provider, _ = _provider([httpx.ConnectError("down"), "ok"])
    assert provider.generate("q") == "ok"


def test_empty_response_is_permanent_error():
    provider, _ = _provider([""])
    with pytest.raises(LLMPermanentError, match="empty"):
        provider.generate("q")


def test_empty_prompt_rejected_without_api_call():
    provider, client = _provider(["x"])
    with pytest.raises(ValueError):
        provider.generate("")
    assert client.models.calls == []


def test_stream_yields_chunks():
    provider, _ = _provider([["a ", "b ", "c"]])
    assert "".join(provider.stream("q")) == "a b c"