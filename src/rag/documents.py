"""Document management for one chat session: validate, chunk, enforce limits, index, delete.

Upload is two steps so a UI can show warnings before anything is embedded: `prepare` parses and
chunks (cheap, nothing stored), `index` embeds and stores. The per-file limits live in
`parse_pdf_bytes`; this layer adds the per-session ones, because embedding is the slow part and a
session must not grow without bound. All user-facing problems are `IngestError` subclasses whose
messages are safe to show. Not thread-safe: one upload at a time per session.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

from rag.chunking import Chunk, chunk_document
from rag.config import AppConfig, ChunkingConfig, LimitsConfig
from rag.ingest.pdf import IngestError, ParsedDocument, parse_pdf_bytes
from rag.pii import PiiFinding, describe_findings, scan_pages
from rag.store import IndexedDocument, VectorStore
from rag.tokens import TokenCounter, make_token_counter

logger = logging.getLogger(__name__)

GEMINI_NOTICE = (
    "Excerpts of this document are sent to the Gemini API when you ask questions. On Google's "
    "free tier, prompts may be used to improve Google's products (check Google's current terms)."
)


class SessionLimitError(IngestError):
    """Adding the document would exceed the per-session document or chunk limit."""


class NoChunksError(IngestError):
    """The PDF has text but it produced no usable chunks."""


@dataclass(frozen=True)
class PreparedDocument:
    """A parsed and chunked document that is not stored yet. `chunks` is empty when the same file
    was already in the session at prepare time (`already_indexed`)."""

    session_id: str
    doc_id: str
    filename: str
    num_pages: int
    chunks: tuple[Chunk, ...]
    warnings: tuple[str, ...]
    already_indexed: bool
    pii: tuple[PiiFinding, ...] = ()  # counts and pages only; the warning text is in `warnings`


@dataclass(frozen=True)
class IndexResult:
    doc_id: str
    filename: str
    chunks_added: int
    already_indexed: bool  # the same file was already in the session; nothing was added
    warnings: tuple[str, ...]


class DocumentService:
    def __init__(
        self,
        store: VectorStore,
        limits: LimitsConfig,
        chunking: ChunkingConfig,
        count_tokens: TokenCounter,
        llm_notice: str = "",
    ) -> None:
        self._store = store
        self._llm_notice = llm_notice
        self._limits = limits
        self._chunking = chunking
        self._count_tokens = count_tokens

    def _check_documents(self, existing: list[IndexedDocument]) -> None:
        limit = self._limits.max_docs_per_session
        if len(existing) >= limit:
            raise SessionLimitError(
                f"This session already has {len(existing)} documents; the limit is {limit}. "
                "Delete one to add another."
            )

    def _check_chunks(self, existing: list[IndexedDocument], new_chunks: int) -> None:
        limit = self._limits.max_chunks_per_session
        total = sum(d.num_chunks for d in existing) + new_chunks
        if total > limit:
            raise SessionLimitError(
                f"Adding this document ({new_chunks} chunks) would bring the session to {total} "
                f"chunks; the limit is {limit}. Delete a document or upload a smaller one."
            )

    @staticmethod
    def _warnings(doc: ParsedDocument, existing: list[IndexedDocument]) -> tuple[str, ...]:
        found: list[str] = []
        if any(d.filename == doc.filename for d in existing):
            found.append(
                f"A different file named '{doc.filename}' is already in this session; "
                "citations will show the same name for both."
            )
        return tuple(found)

    def prepare(self, session_id: str, data: bytes, filename: str) -> PreparedDocument:
        """Parse, chunk and check limits. Nothing is embedded or stored."""
        doc = parse_pdf_bytes(data, filename, self._limits)
        existing = self._store.list_documents(session_id)
        if any(d.doc_id == doc.doc_id for d in existing):
            return PreparedDocument(
                session_id, doc.doc_id, doc.filename, doc.num_pages, (), (), True
            )
        self._check_documents(existing)
        chunks = chunk_document(doc, self._chunking, self._count_tokens)
        if not chunks:
            raise NoChunksError(f"'{doc.filename}' produced no usable text chunks.")
        self._check_chunks(existing, len(chunks))
        warnings = self._warnings(doc, existing)
        findings = scan_pages(doc.pages)
        if findings:
            # counts only: never log what was matched
            logger.info(
                "Possible personal data in '%s': %s",
                doc.filename,
                ", ".join(f"{f.kind}={f.count}" for f in findings),
            )
            warnings += (describe_findings(findings, self._llm_notice),)
        return PreparedDocument(
            session_id,
            doc.doc_id,
            doc.filename,
            doc.num_pages,
            tuple(chunks),
            warnings,
            False,
            tuple(findings),
        )

    def index(self, session_id: str, prepared: PreparedDocument) -> IndexResult:
        """Embed and store a prepared document. Limits are checked again: the session may have
        changed since `prepare`."""
        if prepared.session_id != session_id:
            raise ValueError("this prepared document belongs to another session")
        existing = self._store.list_documents(session_id)
        if any(d.doc_id == prepared.doc_id for d in existing):
            return IndexResult(prepared.doc_id, prepared.filename, 0, True, prepared.warnings)
        if not prepared.chunks:
            raise IngestError(
                f"'{prepared.filename}' is no longer in this session. Upload it again."
            )
        self._check_documents(existing)
        self._check_chunks(existing, len(prepared.chunks))
        added = self._store.add_chunks(session_id, list(prepared.chunks))
        return IndexResult(prepared.doc_id, prepared.filename, added, added == 0, prepared.warnings)

    def add(self, session_id: str, data: bytes, filename: str) -> IndexResult:
        """Prepare and index in one go (CLI and tests)."""
        return self.index(session_id, self.prepare(session_id, data, filename))

    def list_documents(self, session_id: str) -> list[IndexedDocument]:
        return self._store.list_documents(session_id)

    def delete_document(self, session_id: str, doc_id: str) -> int:
        """Remove a document. Returns chunks removed (0 if it was not there). The caller must
        also clear the chat memory of that session."""
        return self._store.delete_document(session_id, doc_id)


def build_document_service(cfg: AppConfig, store: VectorStore) -> DocumentService:
    return DocumentService(
        store,
        cfg.limits,
        cfg.chunking,
        make_token_counter(cfg.embeddings.model_name),
        llm_notice=GEMINI_NOTICE if cfg.llm.provider == "gemini" else "",
    )