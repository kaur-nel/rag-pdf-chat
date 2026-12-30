"""Streamlit app: upload PDFs, ask questions, read cited answers.

Run with:  python -m streamlit run src/rag/ui_app.py

All logic lives in `rag.webapp`. Anything that comes from a document, a model or a file name is
shown with `st.text`, never as markdown or HTML (see the module docstring of `rag.webapp`).
Every browser session gets its own document collection and its own conversation memory; the
models and the vector store are shared.
"""
from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

import streamlit as st

# hosts that run this file directly do not put src/ on the import path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag import webapp  # noqa: E402
from rag.chat import build_chat_session  # noqa: E402
from rag.config import ConfigError  # noqa: E402
from rag.logging_setup import setup_logging  # noqa: E402
from rag.webapp import ChatMessage, Notice, Resources  # noqa: E402

logger = logging.getLogger(__name__)

_LABELS = {"success": "Done", "info": "Note", "warning": "Warning", "error": "Error"}


@st.cache_resource(show_spinner="Loading the models (the first start takes a while)...")
def get_resources() -> Resources:
    setup_logging()
    return webapp.build_resources()


def _export_secrets() -> None:
    """Copy the API key from Streamlit secrets to the environment; .env still works without it."""
    try:
        key = st.secrets.get("GEMINI_API_KEY")
    except FileNotFoundError:  # no secrets file, as in local and Docker runs
        return
    if key:
        os.environ.setdefault("GEMINI_API_KEY", str(key))


def _load_resources() -> Resources:
    _export_secrets()
    try:
        return get_resources()
    except ConfigError as exc:
        st.error(str(exc))
    except Exception:
        logger.exception("Startup failed")
        st.error("The app could not start. Check the terminal for details.")
    st.stop()
    raise SystemExit  # st.stop() ends the script run; this line only helps type checkers


def _init_state(res: Resources) -> None:
    ss = st.session_state
    if "session_id" in ss:
        return
    ss.session_id = webapp.new_session_id()
    ss.chat = build_chat_session(
        res.cfg, res.store, res.llm, ss.session_id, res.reranker
    )
    ss.messages = []
    ss.processed_files = set()
    ss.pending = []
    ss.notices = []
    ss.uploader_key = 0
    ss.questions_asked = 0  # not reset by "New chat"


def _add_notices(notices) -> None:
    st.session_state.notices = webapp.trim_notices([*st.session_state.notices, *notices])


def _show_notice(notice: Notice) -> None:
    st.text(f"{_LABELS.get(notice.kind, 'Note')}: {notice.text}")


# ---- sidebar ------------------------------------------------------------------------------

def _process_uploads(res: Resources) -> None:
    ss = st.session_state
    files = st.file_uploader(
        "Upload PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        key=f"uploader-{ss.uploader_key}",
        help=f"Up to {res.cfg.limits.max_file_mb} MB per file.",
    )
    if not files:
        return
    for file in files:
        if file.file_id in ss.processed_files:
            continue
        ss.processed_files.add(file.file_id)
        with st.spinner(f"Reading {file.name}..."):
            outcome = webapp.handle_upload(res.documents, ss.session_id, file.name, file.getvalue())
        _add_notices(outcome.notices)
        if outcome.pending is not None:
            ss.pending.append(outcome.pending)
    ss.uploader_key += 1  # empties the uploader so the same file can be uploaded again
    st.rerun()


def _show_pending(res: Resources) -> None:
    ss = st.session_state
    for prepared in list(ss.pending):
        for warning in prepared.warnings:
            st.text(f"Warning: {warning}")
        st.text(f"Index {prepared.filename} anyway?")
        yes, no = st.columns(2)
        if yes.button("Index anyway", key=f"pii-yes-{prepared.doc_id}"):
            ss.pending.remove(prepared)
            with st.spinner(f"Indexing {prepared.filename}..."):
                outcome = webapp.confirm_pending(res.documents, ss.session_id, prepared)
            _add_notices(outcome.notices)
            st.rerun()
        if no.button("Skip", key=f"pii-no-{prepared.doc_id}"):
            ss.pending.remove(prepared)
            _add_notices([Notice("info", f"Skipped {prepared.filename}.")])
            st.rerun()


def _show_documents(res: Resources) -> int:
    ss = st.session_state
    docs = res.documents.list_documents(ss.session_id)
    limits = res.cfg.limits
    chunks = sum(d.num_chunks for d in docs)
    st.text(
        f"Documents {len(docs)}/{limits.max_docs_per_session} · "
        f"Chunks {chunks}/{limits.max_chunks_per_session}"
    )
    for doc in docs:
        label, button = st.columns([5, 3])
        label.text(f"{doc.filename} ({doc.num_chunks} chunks)")
        if button.button("Delete", key=f"del-{doc.doc_id}"):
            res.documents.delete_document(ss.session_id, doc.doc_id)
            ss.chat.clear()  # the memory may mention the deleted document
            ss.messages.append(
                ChatMessage(
                    "note",
                    f"Removed {doc.filename}. The conversation memory was cleared.",
                )
            )
            st.rerun()
    return len(docs)


def _sidebar(res: Resources) -> int:
    ss = st.session_state
    with st.sidebar:
        st.header("Documents")
        _process_uploads(res)
        for notice in ss.notices:
            _show_notice(notice)
        _show_pending(res)
        count = _show_documents(res)
        if st.button("New chat", key="new-chat"):
            ss.chat.clear()
            ss.messages = []
            st.rerun()
        st.caption("English documents work best.")
    return count


# ---- chat ---------------------------------------------------------------------------------

def _render(message: ChatMessage) -> None:
    if message.role == "user":
        with st.chat_message("user"):
            st.text(message.text)
        return
    with st.chat_message("assistant"):
        st.text(message.text)
        if message.role == "note":
            return
        if message.searched_for:
            st.text(f"Searched for: {message.searched_for}")
        if message.note:
            st.caption(message.note)
        if message.sources:
            with st.expander(f"Sources ({len(message.sources)})"):
                for row in message.sources:
                    st.text(f"[{row.number}] {row.filename}, page {row.page}")
                    st.text(row.snippet)


def _ask(question: str) -> None:
    ss = st.session_state
    ss.questions_asked += 1
    ss.messages.append(ChatMessage("user", question))
    with st.chat_message("user"):
        st.text(question)
    with st.chat_message("assistant"):
        holder = st.empty()
        try:
            with st.spinner("Searching the documents..."):
                stream = ss.chat.ask_stream(question)  # rewrite and retrieval happen here
                pieces = iter(stream)
                buffer = next(pieces, "")
            holder.text(buffer + " ▌")
            for piece in pieces:
                buffer += piece
                holder.text(buffer + " ▌")
            result = stream.result
            message = webapp.message_from_answer(
                result, question, stream_failed=stream.error is not None
            )
        except Exception as exc:
            if not isinstance(exc, (webapp.QuestionError, webapp.LLMError, webapp.IngestError)):
                logger.exception("Unexpected error while answering")
            message = ChatMessage("note", webapp.friendly_error(exc))
    ss.messages.append(message)
    st.rerun()


def main() -> None:
    st.set_page_config(page_title="Chat with your PDFs", page_icon="📄")
    st.title("Chat with your PDFs")
    res = _load_resources()
    _init_state(res)
    doc_count = _sidebar(res)

    for message in st.session_state.messages:
        _render(message)
    if doc_count == 0:
        st.info("Upload a PDF in the sidebar to start.")
    limit = res.cfg.limits.max_questions_per_session
    used_up = st.session_state.questions_asked >= limit
    if used_up:
        st.info(f"This demo allows {limit} questions per session, and you have used them all.")
    question = st.chat_input(
        "Ask a question about your documents",
        max_chars=res.cfg.limits.max_question_chars,
        disabled=doc_count == 0 or used_up,
    )
    if question and not used_up:
        _ask(question)


main()
