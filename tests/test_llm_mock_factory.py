import pytest
import yaml

from rag.config import DEFAULT_CONFIG_PATH, ConfigError, load_config
from rag.llm.base import LLMTransientError
from rag.llm.factory import build_provider
from rag.llm.mock import MockLLM


def _cfg_with_provider(tmp_path, provider):
    data = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    data["llm"]["provider"] = provider
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return load_config(path)


def test_mock_returns_canned_and_records_calls():
    llm = MockLLM(responses=["first", "second"])
    assert llm.generate("q1", system="s") == "first"
    assert llm.generate("q2") == "second"
    assert llm.generate("q3") == "mock answer"
    assert llm.calls[0] == ("q1", "s")


def test_mock_raises_injected_exception():
    llm = MockLLM(responses=[LLMTransientError("boom")])
    with pytest.raises(LLMTransientError):
        llm.generate("q")


def test_mock_stream_yields_chunks():
    llm = MockLLM(responses=["hello big world"])
    assert "".join(llm.stream("q")).strip() == "hello big world"


def test_mock_rejects_empty_prompt():
    with pytest.raises(ValueError):
        MockLLM().generate("   ")


def test_factory_builds_mock(tmp_path):
    cfg = _cfg_with_provider(tmp_path, "mock")
    assert build_provider(cfg).name == "mock"


def test_factory_gemini_without_key_fails_fast(tmp_path, monkeypatch):
    cfg = _cfg_with_provider(tmp_path, "gemini")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ConfigError, match="GEMINI_API_KEY"):
        build_provider(cfg)


def test_factory_ollama_not_implemented(tmp_path):
    cfg = _cfg_with_provider(tmp_path, "ollama")
    with pytest.raises(ConfigError, match="not implemented"):
        build_provider(cfg)