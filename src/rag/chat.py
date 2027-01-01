"""A chat session: remember the conversation, rewrite follow-up questions, then answer.

The standalone (rewritten) question is what gets retrieved and put in the answer prompt. The
history itself only ever reaches the rewrite prompt, so answers stay grounded in the documents.
A turn is remembered only when it ended in a usable result: an answer that cites a real excerpt,
or an honest "I don't know". Everything else (errors, broken or abandoned streams, nothing
uploaded, nothing retrieved, uncited or self-contradicting answers) is left out so it cannot steer
later questions.
"""
from __future__ import annotations

import logging
from dataclasses import replace

from rag.answer import Answer, AnswerService, AnswerStream, build_answer_service
from rag.config import AppConfig
from rag.llm.base import LLMProvider
from rag.memory import ConversationMemory, build_memory
from rag.rerank import Reranker
from rag.rewrite import Rewrite, rewrite_question
from rag.summary import is_summary_request
from rag.store import VectorStore

logger = logging.getLogger(__name__)

_REMEMBERED_STATUSES = frozenset({"answered", "abstained"})


class ChatSession:
    """One user's conversation over one document session. Not thread-safe."""

    def __init__(
        self,
        service: AnswerService,
        llm: LLMProvider,
        memory: ConversationMemory,
        session_id: str,
        max_question_chars: int,
    ) -> None:
        if max_question_chars < 1:
            raise ValueError("max_question_chars must be at least 1")
        self._service = service
        self._llm = llm
        self._memory = memory
        self._session_id = session_id
        self._max_chars = max_question_chars

    @property
    def memory(self) -> ConversationMemory:
        return self._memory

    def clear(self) -> None:
        """Forget the conversation. Call this when the session's documents are deleted."""
        self._memory.clear()

    def _standalone(self, question: str) -> tuple[str, Rewrite]:
        """Validate the question first (no LLM call if it is bad), then rewrite it."""
        original = self._service.check_question(question)
        if is_summary_request(original):  # needs no context, and a rewrite could change it
            rewrite = Rewrite(original, "no_history")
        else:
            rewrite = rewrite_question(
                self._llm, self._memory.turns(), original, self._max_chars
            )
        logger.info("rewrite status=%s", rewrite.status)
        return original, rewrite

    def _finish(self, original: str, standalone: str, answer: Answer) -> Answer:
        answer = replace(answer, standalone_question=standalone)
        if answer.status in _REMEMBERED_STATUSES and not answer.partial:
            self._memory.add(original, answer.text)
        return answer

    def ask(self, question: str) -> Answer:
        original, rewrite = self._standalone(question)
        answer = self._service.ask(self._session_id, rewrite.question)
        return self._finish(original, rewrite.question, answer)

    def ask_stream(self, question: str) -> AnswerStream:
        """The rewrite call, if any, happens now; the answer text then streams as it arrives.

        The turn is stored when iteration finishes, and only if it ended normally.
        """
        original, rewrite = self._standalone(question)
        standalone = rewrite.question
        return self._service.ask_stream(
            self._session_id,
            standalone,
            on_finish=lambda answer: self._finish(original, standalone, answer),
        )


def build_chat_session(
    cfg: AppConfig,
    store: VectorStore,
    llm: LLMProvider,
    session_id: str,
    reranker: Reranker | None = None,
) -> ChatSession:
    return ChatSession(
        build_answer_service(cfg, store, llm, reranker),
        llm,
        build_memory(cfg),
        session_id,
        cfg.limits.max_question_chars,
    )
