"""Grounded answering: retrieve, ask the LLM, then check the citations in what it said.

The LLM is told to cite excerpts as [n]. We never trust that: markers are mapped back to file and
page by us, numbers that point at no excerpt are dropped, and every answer gets a status that says
how far it can be trusted. The LLM is not called when there is nothing to answer from.
"""
from __future__ import annotations

import logging
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Literal

from rag.config import AppConfig
from rag.llm.base import LLMError, LLMPermanentError, LLMProvider
from rag.prompt import NO_ANSWER, BuiltPrompt, Source, build_prompt
from rag.rerank import Reranker
from rag.retrieval import Retriever, build_retriever
from rag.store import VectorStore
from rag.summary import is_summary_request, opening_chunks

logger = logging.getLogger(__name__)

NO_DOCUMENTS_MESSAGE = "No documents have been uploaded yet. Upload a PDF first."

# answered      cites at least one real excerpt
# abstained     said exactly "I don't know based on the documents." and cited nothing
# uncited       gave an answer but cited no real excerpt: treat as unverified
# ungrounded    contradicts itself (says it does not know and also answers or cites)
# no_documents  the session has no documents; the LLM was not called
# no_results    retrieval found nothing; the LLM was not called
Status = Literal["answered", "abstained", "uncited", "ungrounded", "no_documents", "no_results"]

# "[1]", "[1, 2]", "[1-3]": the shapes models actually produce
_MARKER = re.compile(r"\[\s*(\d+(?:\s*[,\u2013-]\s*\d+)*)\s*\]")
_RANGE = re.compile(r"(\d+)\s*[\u2013-]\s*(\d+)")
_MAX_RANGE = 50


class QuestionError(ValueError):
    """The question is empty or longer than the configured limit."""


@dataclass(frozen=True)
class Citation:
    number: int
    chunk_id: str
    doc_id: str
    filename: str
    page_number: int


@dataclass(frozen=True)
class Answer:
    text: str
    status: Status
    citations: list[Citation] = field(default_factory=list)  # real ones, first-mention order
    sources: list[Source] = field(default_factory=list)  # every excerpt the LLM was shown
    invalid_citations: list[int] = field(default_factory=list)  # numbers that matched no excerpt
    partial: bool = False  # the stream broke part-way; text is only what arrived
    # the question actually used for retrieval; set by ChatSession, empty for a plain AnswerService
    standalone_question: str = ""

    @property
    def grounded(self) -> bool:
        return self.status == "answered" and not self.partial

    @property
    def cited_pages(self) -> list[tuple[str, int]]:
        """Unique (filename, page) pairs, one per document and page, in first-mention order."""
        seen: set[tuple[str, int]] = set()
        pages: list[tuple[str, int]] = []
        for c in self.citations:
            key = (c.doc_id, c.page_number)
            if key not in seen:
                seen.add(key)
                pages.append((c.filename, c.page_number))
        return pages


def _numbers(body: str) -> list[int]:
    found: list[int] = []
    for part in re.split(r"\s*,\s*", body.strip()):
        span = _RANGE.fullmatch(part)
        if span is None:
            found.append(int(part))
            continue
        start, end = int(span[1]), int(span[2])
        if start <= end and end - start <= _MAX_RANGE:
            found.extend(range(start, end + 1))
        else:
            found.extend([start, end])
    return found


def _normalise(text: str) -> str:
    text = text.replace("\u2019", "'").replace("\u2018", "'").lower()
    return re.sub(r"\s+", " ", text).strip(" .!\"'*_\n\t")


def build_answer(text: str, sources: list[Source], partial: bool = False) -> Answer:
    """Check the LLM's text against the excerpts it was given and classify it."""
    if not text.strip():
        raise LLMPermanentError("The LLM returned an empty answer")

    valid_numbers = {s.number for s in sources}
    by_number = {s.number: s for s in sources}
    cited: list[int] = []
    invalid: list[int] = []
    seen_marker = False

    def fix(match: re.Match[str]) -> str:
        nonlocal seen_marker
        seen_marker = True
        numbers = _numbers(match.group(1))
        keep = [n for n in numbers if n in valid_numbers]
        for n in numbers:
            if n in valid_numbers:
                if n not in cited:
                    cited.append(n)
            elif n not in invalid:
                invalid.append(n)
        if len(keep) == len(numbers):
            return match.group(0)
        return f"[{', '.join(str(n) for n in keep)}]" if keep else ""

    cleaned = _MARKER.sub(fix, text).strip()
    if invalid:  # tidy the gaps left by removed markers
        cleaned = re.sub(r"[ \t]{2,}", " ", re.sub(r"[ \t]+([.,;:!?])", r"\1", cleaned))

    no_markers = _normalise(_MARKER.sub("", text))
    wanted = _normalise(NO_ANSWER)
    citations = [
        Citation(n, by_number[n].chunk_id, by_number[n].doc_id, by_number[n].filename,
                 by_number[n].page_number)
        for n in cited
    ]

    status: Status
    if no_markers == wanted and not seen_marker:
        return Answer(NO_ANSWER, "abstained", [], sources, [], partial)
    if wanted in no_markers:
        status = "ungrounded"
        citations = []
    elif citations:
        status = "answered"
    else:
        status = "uncited"
    return Answer(cleaned, status, citations, sources, invalid, partial)


class AnswerStream:
    """Iterate to receive text as it arrives; read .result once iteration has finished.

    If the stream breaks after some text arrived, iteration ends normally, .error holds the
    failure and .result is marked partial. A failure before any text is raised.

    `on_finish`, if given, is called once with the finished Answer and returns the Answer to
    expose as .result. It runs only when iteration completes (also after a broken stream), never
    for a stream that fails before any text or is abandoned part-way.
    """

    def __init__(
        self,
        pieces: Iterator[str],
        finish: Callable[[str, bool], Answer],
        on_finish: Callable[[Answer], Answer] | None = None,
    ) -> None:
        self._pieces = pieces
        self._finish = finish
        self._on_finish = on_finish
        self._answer: Answer | None = None
        self.error: LLMError | None = None

    @classmethod
    def resolved(
        cls, answer: Answer, on_finish: Callable[[Answer], Answer] | None = None
    ) -> AnswerStream:
        """A stream for an answer that needed no LLM call: yields its text once."""
        return cls(iter([answer.text]), lambda _text, _partial: answer, on_finish)

    @property
    def result(self) -> Answer:
        if self._answer is None:
            raise RuntimeError("the stream has not finished; iterate it to the end first")
        return self._answer

    def __iter__(self) -> Iterator[str]:
        if self._answer is not None:
            return
        parts: list[str] = []
        partial = False
        try:
            for piece in self._pieces:
                parts.append(piece)
                yield piece
        except LLMError as exc:
            if not "".join(parts).strip():
                raise
            self.error = exc
            partial = True
            logger.warning("Answer stream broke after %d chunks: %s", len(parts), exc)
        answer = self._finish("".join(parts), partial)
        self._answer = self._on_finish(answer) if self._on_finish else answer


class AnswerService:
    def __init__(
        self,
        retriever: Retriever,
        store: VectorStore,
        llm: LLMProvider,
        max_question_chars: int = 1000,
        summary_chunks: int = 8,
    ) -> None:
        if max_question_chars < 1:
            raise ValueError("max_question_chars must be at least 1")
        self._retriever = retriever
        self._store = store
        self._llm = llm
        self._max_chars = max_question_chars
        self._summary_chunks = summary_chunks

    def check_question(self, question: str) -> str:
        """Return the stripped question, or raise QuestionError if it is empty or too long."""
        if not isinstance(question, str) or not question.strip():
            raise QuestionError("Please type a question.")
        question = question.strip()
        if len(question) > self._max_chars:
            raise QuestionError(
                f"The question is {len(question)} characters; the limit is {self._max_chars}."
            )
        return question

    def _prepare(self, session_id: str, question: str) -> BuiltPrompt | Answer:
        """Validate, retrieve and build the prompt, or return an answer that needs no LLM."""
        question = self.check_question(question)
        if not self._store.list_documents(session_id):
            return Answer(NO_DOCUMENTS_MESSAGE, "no_documents")
        if is_summary_request(question):
            chunks = opening_chunks(self._store.get_all_chunks(session_id), self._summary_chunks)
        else:
            chunks = self._retriever.search(session_id, question)
        if not chunks:
            return Answer(NO_ANSWER, "no_results")
        return build_prompt(question, chunks)

    def ask(self, session_id: str, question: str) -> Answer:
        prepared = self._prepare(session_id, question)
        if isinstance(prepared, Answer):
            return prepared
        text = self._llm.generate(prepared.prompt, system=prepared.system)
        answer = build_answer(text, prepared.sources)
        logger.info(
            "answered status=%s excerpts=%d cited=%d invalid=%d",
            answer.status, len(prepared.sources), len(answer.citations),
            len(answer.invalid_citations),
        )
        return answer

    def ask_stream(
        self,
        session_id: str,
        question: str,
        on_finish: Callable[[Answer], Answer] | None = None,
    ) -> AnswerStream:
        prepared = self._prepare(session_id, question)
        if isinstance(prepared, Answer):
            return AnswerStream.resolved(prepared, on_finish)
        sources = prepared.sources
        return AnswerStream(
            self._llm.stream(prepared.prompt, system=prepared.system),
            lambda text, partial: build_answer(text, sources, partial),
            on_finish,
        )


def build_answer_service(
    cfg: AppConfig, store: VectorStore, llm: LLMProvider, reranker: Reranker | None = None
) -> AnswerService:
    return AnswerService(
        build_retriever(cfg, store, reranker),
        store,
        llm,
        max_question_chars=cfg.limits.max_question_chars,
        summary_chunks=cfg.retrieval.summary_chunks,
    )
