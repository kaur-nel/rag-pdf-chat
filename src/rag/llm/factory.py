"""Build the LLM provider named in the config."""
from __future__ import annotations

from rag.config import AppConfig, ConfigError, require_api_key
from rag.llm.base import LLMProvider
from rag.llm.gemini import GeminiProvider
from rag.llm.mock import MockLLM


def build_provider(cfg: AppConfig) -> LLMProvider:
    provider = cfg.llm.provider
    if provider == "mock":
        return MockLLM()
    if provider == "gemini":
        return GeminiProvider(require_api_key("gemini"), cfg.llm)
    raise ConfigError(f"LLM provider '{provider}' is not implemented yet")