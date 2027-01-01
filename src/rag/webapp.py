"""Logic behind the Streamlit app, kept free of Streamlit so it can be tested directly.

Everything the browser shows that comes from a document, a model or a file name is treated as
untrusted text. The app renders it as plain text (never markdown or HTML): a markdown image or
link smuggled into an answer by an injected instruction could otherwise send the user's question
to a third party.
"""
from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from uuid import uuid4

from rag.answer import Answer, QuestionError
from rag.config import AppConfig, ConfigError, load_config
from rag.documents import DocumentService, PreparedDocument, build_document_service
from rag.embeddings import SentenceTransformerEmbedder, TextEmbedder
from rag.ingest.pdf import IngestError
from rag.llm.base import (
    LLMError,
    LLMPermanentError,
    LLMProvider,
    LLMQuotaExhaustedError,
    LLMTransientError,
)
from rag.llm.factory import build_provider
from rag.rerank import Reranker
from rag.retrieval import build_reranker
from rag.store import VectorStore
from rag.summary import is_summary_request

logger = logging.getLogger(__name__)

WEB_PREFIX = "web-"
SNIPPET_CHARS = 400
MAX_NOTICES = 10


class LockedEmbedder:
    """One model instance is shared by every browser session; only one may use it at a time."""

    def __init__(self, inner: TextEmbedder) -> None:
        self._inner = inner
        self._lock = threading.Lock()

    def embed(self, texts: list[str]) -> list[list[float]]:
        with self._lock:
            return self._inner.embed(texts)


@dataclass(frozen=True)
class Resources:
    """Built once per server process and shared by all sessions."""

    cfg: AppConfig
    store: VectorStore
    llm: LLMProvider
    documents: DocumentService
    reranker: Reranker | None = None  # loaded once; None when the method has no reranking


def new_session_id() -> str:
    return WEB_PREFIX + uuid4().hex[:12]


def purge_web_sessions(store: VectorStore) -> int:
    """Delete every browser session left over from an earlier run (their chats are gone)."""
    stale = [s for s in store.list_sessions() if s.startswith(WEB_PREFIX)]
    for session_id in stale:
        store.delete_session(session_id)
    return len(stale)


def build_resources(cfg: AppConfig | None = None) -> Resources:
    """Load the models and open the store. Slow on the first start (tens of seconds)."""
    cfg = cfg or load_config()
    embedder = LockedEmbedder(
        SentenceTransformerEmbedder(cfg.embeddings.model_name, cfg.embeddings.max_seq_length)
    )
    store = VectorStore(embedder, persist_dir=cfg.paths.vector_store_dir)
    purged = purge_web_sessions(store)
    if purged:
        logger.info("Removed %d session(s) left over from an earlier run", purged)
    llm = build_provider(cfg)  # fails fast if the API key is missing
    return Resources(cfg, store, llm, build_document_service(cfg, store), build_reranker(cfg))


def friendly_error(exc: Exception) -> str:
    """A message that is safe to show: no tracebacks, no API details."""
    if isinstance(exc, (QuestionError, IngestError, ConfigError)):
        return str(exc)
    if isinstance(exc, LLMQuotaExhaustedError):
        return (
            "The daily request limit of the language model has been reached. "
            "It resets at midnight Pacific time. Please try again later."
        )
    if isinstance(exc, LLMTransientError):
        return "The language model is busy or unreachable right now. Please try again shortly."
    if isinstance(exc, LLMPermanentError):
        return "The language model could not answer this request."
    if isinstance(exc, LLMError):
        return "The language model could not be used for this request."
    return "Something went wrong. Please try again."


# ---- uploads ------------------------------------------------------------------------------

@dataclass(frozen=True)
class Notice:
    kind: str  # "success", "info", "warning" or "error"
    text: str


@dataclass(frozen=True)
class UploadOutcome:
    notices: tuple[Notice, ...]
    pending: PreparedDocument | None = None  # waiting for the user to confirm a PII warning


def _index(documents: DocumentService, session_id: str, prepared: PreparedDocument,
           name: str) -> UploadOutcome:
    try:
        result = documents.index(session_id, prepared)
    except IngestError as exc:
        return UploadOutcome((Notice("error", f"{name}: {friendly_error(exc)}"),))
    if result.already_indexed:
        return UploadOutcome((Notice("info", f"{name} is already in this session."),))
    notices = [Notice("success", f"Indexed {name}: {result.chunks_added} chunks.")]
    notices += [Notice("warning", w) for w in result.warnings]
    return UploadOutcome(tuple(notices))


def handle_upload(
    documents: DocumentService, session_id: str, name: str, data: bytes
) -> UploadOutcome:
    """Validate and index one uploaded file. A file with a PII warning is not indexed: it comes
    back as `pending` so the user can confirm or skip it."""
    try:
        prepared = documents.prepare(session_id, data, name)
    except IngestError as exc:
        return UploadOutcome((Notice("error", f"{name}: {friendly_error(exc)}"),))
    except Exception:
        logger.exception("Unexpected error while preparing an upload")
        return UploadOutcome((Notice("error", f"{name}: {friendly_error(RuntimeError())}"),))
    if prepared.already_indexed:
        return UploadOutcome((Notice("info", f"{name} is already in this session."),))
    if prepared.pii:
        return UploadOutcome((), pending=prepared)
    return _safe_index(documents, session_id, prepared, name)


def confirm_pending(
    documents: DocumentService, session_id: str, prepared: PreparedDocument
) -> UploadOutcome:
    return _safe_index(documents, session_id, prepared, prepared.filename)


def _safe_index(documents: DocumentService, session_id: str, prepared: PreparedDocument,
                name: str) -> UploadOutcome:
    try:
        return _index(documents, session_id, prepared, name)
    except Exception:
        logger.exception("Unexpected error while indexing an upload")
        return UploadOutcome((Notice("error", f"{name}: {friendly_error(RuntimeError())}"),))


def trim_notices(notices: list[Notice]) -> list[Notice]:
    return notices[-MAX_NOTICES:]


# ---- chat messages ------------------------------------------------------------------------

@dataclass(frozen=True)
class SourceRow:
    number: int
    filename: str
    page: int
    snippet: str


@dataclass(frozen=True)
class ChatMessage:
    role: str  # "user", "assistant" or "note"
    text: str
    note: str = ""  # a fixed warning about the answer, never document text
    searched_for: str = ""
    sources: tuple[SourceRow, ...] = ()


def status_note(answer: Answer, stream_failed: bool = False) -> str:
    if answer.partial or stream_failed:
        return (
            "The answer was cut off because the connection broke. "
            "It was not added to the conversation memory."
        )
    if answer.status == "uncited":
        return (
            "Not verified: this answer does not cite the documents, "
            "so it may not come from them."
        )
    if answer.status == "ungrounded":
        return (
            "Not verified: the model said it does not know and also gave details. "
            "Treat this answer with care."
        )
    return ""


def cited_sources(answer: Answer, limit: int = SNIPPET_CHARS) -> tuple[SourceRow, ...]:
    """The excerpts the answer actually cites, with a short plain-text snippet each."""
    by_number = {s.number: s for s in answer.sources}
    rows = []
    for citation in answer.citations:
        source = by_number.get(citation.number)
        if source is None:
            continue
        text = " ".join(source.text.split())
        snippet = text if len(text) <= limit else text[:limit].rstrip() + "..."
        rows.append(SourceRow(citation.number, source.filename, source.page_number, snippet))
    return tuple(rows)


def message_from_answer(
    answer: Answer, question: str, stream_failed: bool = False
) -> ChatMessage:
    """`question` is what the user typed; the rewrite is shown only when it differs."""
    searched = answer.standalone_question
    if searched.strip() == question.strip():
        searched = ""
    note = status_note(answer, stream_failed)
    if answer.sources and is_summary_request(question):
        note = f"Based only on the opening sections, not the full text. {note}".strip()
    return ChatMessage(
        "assistant",
        answer.text,
        note=note,
        searched_for=searched,
        sources=cited_sources(answer),
    )
