"""Chat with one PDF in the terminal, with follow-up question rewriting:
python -m rag.chat_demo file.pdf [--stream]

Type a question and press Enter. /clear forgets the conversation, /quit (or Ctrl+C) leaves.
"""
from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Callable
from pathlib import Path

from rag.answer import Answer, QuestionError
from rag.ask import _print_summary  # the same status and sources report as `python -m rag.ask`
from rag.chat import ChatSession, build_chat_session
from rag.chunking import chunk_document
from rag.config import ConfigError, load_config
from rag.embeddings import SentenceTransformerEmbedder
from rag.ingest.pdf import IngestError, parse_pdf_file
from rag.llm.base import LLMError, LLMQuotaExhaustedError
from rag.llm.factory import build_provider
from rag.logging_setup import setup_logging
from rag.store import VectorStore
from rag.tokens import make_token_counter

logger = logging.getLogger(__name__)

PROMPT = "\nyou> "
_QUIT = {"/quit", "/exit"}


def _ask(session: ChatSession, question: str, stream: bool) -> tuple[Answer, LLMError | None]:
    if not stream:
        answer = session.ask(question)
        print(answer.text)
        return answer, None
    pieces = session.ask_stream(question)
    streamed = ""
    for piece in pieces:
        streamed += piece
        print(piece, end="", flush=True)
    print()
    answer = pieces.result
    if answer.text.strip() != streamed.strip():
        print(f"\nafter checking citations:\n{answer.text}")
    return answer, pieces.error


def _chat_loop(session: ChatSession, stream: bool, read: Callable[[str], str]) -> int:
    while True:
        try:
            line = read(PROMPT).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not line:
            continue
        if line.lower() in _QUIT:
            return 0
        if line.lower() == "/clear":
            session.clear()
            print("conversation cleared")
            continue
        try:
            answer, error = _ask(session, line, stream)
        except QuestionError as exc:
            print(exc)
            continue
        except LLMQuotaExhaustedError as exc:
            logger.error("%s", exc)
            return 1
        except LLMError as exc:
            logger.error("%s (nothing was stored; you can ask again)", exc)
            continue
        if answer.standalone_question and answer.standalone_question != line:
            print(f"\nsearched for: {answer.standalone_question}")
        _print_summary(answer, error)
        print(f"remembered turns: {len(session.memory)}")


def main(argv: list[str] | None = None, read: Callable[[str], str] = input) -> int:
    parser = argparse.ArgumentParser(description="Chat with one PDF")
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--session", default=None, help="default: one session per PDF")
    parser.add_argument("--stream", action="store_true", help="print answers as they arrive")
    args = parser.parse_args(argv)

    setup_logging()
    try:
        cfg = load_config()
        doc = parse_pdf_file(args.pdf, cfg.limits)
        session_id = args.session or f"ask-{doc.doc_id}"
        chunks = chunk_document(doc, cfg.chunking, make_token_counter(cfg.embeddings.model_name))
        embedder = SentenceTransformerEmbedder(
            cfg.embeddings.model_name, cfg.embeddings.max_seq_length
        )
        store = VectorStore(embedder, persist_dir=cfg.paths.vector_store_dir)
        added = store.add_chunks(session_id, chunks)
        print(f"{doc.filename}: " + (f"indexed {added} chunks" if added else "already indexed"))

        llm = build_provider(cfg)
        session = build_chat_session(cfg, store, llm, session_id)
        print(
            f"provider={llm.name} model={cfg.llm.model} retrieval={cfg.retrieval.method} "
            f"top_k={cfg.retrieval.top_k} memory={cfg.memory.max_turns} turns"
        )
        print("Ask a question. /clear forgets the conversation, /quit leaves.")
    except (ConfigError, IngestError, LLMError, FileNotFoundError, ValueError) as exc:
        logger.error("%s", exc)
        return 1
    return _chat_loop(session, args.stream, read)


if __name__ == "__main__":
    sys.exit(main())