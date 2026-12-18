"""Ask one question about one PDF with the real pipeline:
python -m rag.ask file.pdf "your question" [--stream]
"""
from __future__ import annotations

import argparse
import logging
import re
import sys
from pathlib import Path

from rag.answer import Answer, AnswerStream, build_answer_service
from rag.chunking import chunk_document
from rag.config import ConfigError, load_config
from rag.embeddings import SentenceTransformerEmbedder
from rag.ingest.pdf import IngestError, parse_pdf_file
from rag.llm.base import LLMError
from rag.llm.factory import build_provider
from rag.logging_setup import setup_logging
from rag.store import VectorStore
from rag.tokens import make_token_counter

logger = logging.getLogger(__name__)

_NOT_VERIFIED = {
    "uncited": "the answer cites no excerpt, so it is not verified",
    "ungrounded": "the answer says it does not know and also answers or cites",
}


def _snippet(text: str, limit: int = 200) -> str:
    flat = re.sub(r"\s+", " ", text).strip()
    return flat if len(flat) <= limit else flat[:limit].rstrip() + "..."


def _print_summary(answer: Answer, error: LLMError | None = None) -> None:
    print(f"\nstatus: {answer.status}")
    if answer.status in _NOT_VERIFIED:
        print(f"WARNING: {_NOT_VERIFIED[answer.status]}")
    if answer.invalid_citations:
        numbers = ", ".join(str(n) for n in answer.invalid_citations)
        print(f"removed citations to excerpts that do not exist: {numbers}")
    if answer.partial:
        print(f"WARNING: the answer is incomplete, the stream broke: {error}")
    if answer.citations:
        by_number = {s.number: s for s in answer.sources}
        print("sources cited:")
        for c in answer.citations:
            snippet = _snippet(by_number[c.number].text)
            print(f"  [{c.number}] {c.filename} p.{c.page_number}: {snippet}")
    elif answer.sources:
        print(f"excerpts shown to the model: {len(answer.sources)}; none were cited")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ask a question about one PDF")
    parser.add_argument("pdf", type=Path)
    parser.add_argument("question")
    parser.add_argument("--session", default=None, help="default: one session per PDF")
    parser.add_argument("--stream", action="store_true", help="print the answer as it arrives")
    args = parser.parse_args(argv)

    setup_logging()
    try:
        cfg = load_config()
        doc = parse_pdf_file(args.pdf, cfg.limits)
        session = args.session or f"ask-{doc.doc_id}"
        chunks = chunk_document(doc, cfg.chunking, make_token_counter(cfg.embeddings.model_name))
        embedder = SentenceTransformerEmbedder(
            cfg.embeddings.model_name, cfg.embeddings.max_seq_length
        )
        store = VectorStore(embedder, persist_dir=cfg.paths.vector_store_dir)
        added = store.add_chunks(session, chunks)
        print(f"{doc.filename}: " + (f"indexed {added} chunks" if added else "already indexed"))

        llm = build_provider(cfg)
        service = build_answer_service(cfg, store, llm)
        print(
            f"provider={llm.name} model={cfg.llm.model} "
            f"retrieval={cfg.retrieval.method} top_k={cfg.retrieval.top_k}"
        )
        print(f"question: {args.question.strip()}\n\nanswer:")

        error: LLMError | None = None
        if args.stream:
            stream: AnswerStream = service.ask_stream(session, args.question)
            streamed = ""
            for piece in stream:
                streamed += piece
                print(piece, end="", flush=True)
            print()
            answer, error = stream.result, stream.error
            if answer.text.strip() != streamed.strip():
                print(f"\nafter checking citations:\n{answer.text}")
        else:
            answer = service.ask(session, args.question)
            print(answer.text)
        _print_summary(answer, error)
    # ValueError covers QuestionError (a bad question)
    except (ConfigError, IngestError, LLMError, FileNotFoundError, ValueError) as exc:
        logger.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())