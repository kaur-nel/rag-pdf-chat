"""Abstract LLM interface and error types shared by all providers."""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator

from rag.llm.usage import UsageLog


class LLMError(Exception):
    """Base class for LLM provider errors."""


class LLMTransientError(LLMError):
    """A failure worth retrying (rate limit, server error, timeout)."""


class LLMPermanentError(LLMError):
    """A failure that retrying will not fix (bad request, empty or blocked response)."""


class LLMQuotaExhaustedError(LLMPermanentError):
    """The provider's daily quota is used up: retrying cannot succeed until it resets."""


class LLMProvider(ABC):
    """Interface every provider implements."""

    name: str

    def __init__(self) -> None:
        self.usage = UsageLog()

    @abstractmethod
    def generate(self, prompt: str, system: str | None = None) -> str:
        """Return the full answer text."""

    @abstractmethod
    def stream(self, prompt: str, system: str | None = None) -> Iterator[str]:
        """Yield the answer text in chunks."""


def validate_prompt(prompt: str) -> None:
    """Reject empty prompts before spending an API call."""
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")