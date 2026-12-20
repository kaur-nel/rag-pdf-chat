"""Bounded conversation memory used only to rewrite follow-up questions.

The answer prompt never sees this history (answers stay grounded in the documents); it is read by
the question rewriter. Keeping it small limits cost and limits how much untrusted text from earlier
answers can reach a prompt.
"""
from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass

from rag.config import AppConfig

logger = logging.getLogger(__name__)

ELLIPSIS = "\u2026"


@dataclass(frozen=True)
class Turn:
    question: str
    answer: str


class ConversationMemory:
    """The last `max_turns` question/answer pairs of one chat session. Not thread-safe."""

    def __init__(self, max_turns: int, max_chars_per_turn: int) -> None:
        if max_turns < 1:
            raise ValueError("max_turns must be at least 1")
        if max_chars_per_turn < 2:
            raise ValueError("max_chars_per_turn must be at least 2")
        self._max_chars = max_chars_per_turn
        self._turns: deque[Turn] = deque(maxlen=max_turns)

    def __len__(self) -> int:
        return len(self._turns)

    def add(self, question: str, answer: str) -> None:
        """Store one finished turn. Empty text is rejected and nothing is stored."""
        question = question.strip()
        answer = answer.strip()
        if not question:
            raise ValueError("question is empty")
        if not answer:
            raise ValueError("answer is empty")
        self._turns.append(Turn(question, answer))

    def turns(self) -> list[Turn]:
        """Oldest first, each answer cut to the character limit. Returns a new list."""
        return [Turn(t.question, self._cut(t.answer)) for t in self._turns]

    def clear(self) -> None:
        """Forget everything. The UI must call this when documents are deleted."""
        self._turns.clear()
        logger.debug("Conversation memory cleared")

    def _cut(self, text: str) -> str:
        if len(text) <= self._max_chars:
            return text
        return text[: self._max_chars - 1].rstrip() + ELLIPSIS


def build_memory(cfg: AppConfig) -> ConversationMemory:
    return ConversationMemory(cfg.memory.max_turns, cfg.memory.max_chars_per_turn)