"""Deterministic mock LLM, used only in tests."""
from __future__ import annotations

from collections.abc import Iterator

from rag.llm.base import LLMProvider, validate_prompt


class MockLLM(LLMProvider):
    """Returns canned responses in order; an Exception in the list is raised instead."""

    name = "mock"

    def __init__(
        self,
        responses: list[str | Exception] | None = None,
        default: str = "mock answer",
    ):
        super().__init__()
        self._responses = list(responses or [])
        self._default = default
        self.calls: list[tuple[str, str | None]] = []

    def _next(self) -> str:
        item = self._responses.pop(0) if self._responses else self._default
        if isinstance(item, Exception):
            self.usage.record_failure()
            raise item
        self.usage.record(None, None)  # the mock has no token counts
        return item

    def generate(self, prompt: str, system: str | None = None) -> str:
        validate_prompt(prompt)
        self.calls.append((prompt, system))
        return self._next()

    def stream(self, prompt: str, system: str | None = None) -> Iterator[str]:
        validate_prompt(prompt)
        self.calls.append((prompt, system))
        text = self._next()
        for word in text.split(" "):
            yield word + " "