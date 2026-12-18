"""Index a PDF and search it: python -m rag.index_demo file.pdf "your question" """
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

from rag.chunking import chunk_document
from rag.config import ConfigError, load_config
from rag.embeddings import SentenceTransformerEmbedder
from rag.ingest.pdf import IngestError, parse_pdf_file
from rag.logging_setup import setup_logging
from rag.retrieval import build_retriever
from rag.store import VectorStore
from rag.tokens import make_token_counter

logger = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Index a PDF and run a search")
    parser.add_argument("pdf", type=Path)
    parser.add_argument("question")
    parser.add_argument("--session", default="demo")
    parser.add_argument("--top-k", type=int, default=None)
    args = parser.parse_args(argv)

    setup_logging()
    try:
        cfg = load_config()
        doc = parse_pdf_file(args.pdf, cfg.limits)
        counter = make_token_counter(cfg.embeddings.model_name)
        chunks = chunk_document(doc, cfg.chunking, counter)
        embedder = SentenceTransformerEmbedder(
            cfg.embeddings.model_name, cfg.embeddings.max_seq_length
        )
        store = VectorStore(embedder, persist_dir=cfg.paths.vector_store_dir)

        started = time.perf_counter()
        added = store.add_chunks(args.session, chunks)
        elapsed = time.perf_counter() - started
        if added:
            print(f"indexed {added} chunks in {elapsed:.1f}s")
        else:
            print("already indexed in this session; nothing to do")
        for item in store.list_documents(args.session):
            print(f"  in store: {item.filename} ({item.num_chunks} chunks)")

        retriever = build_retriever(cfg, store)
        top_k = args.top_k or cfg.retrieval.top_k
        print(f"method: {cfg.retrieval.method}")
        for hit in retriever.retrieve(args.session, args.question, cfg.retrieval.method, top_k):
            snippet = hit.text[:160].replace("\n", " ")
            print(f"[{hit.score:.3f}] {hit.filename} p.{hit.page_number}: {snippet}...")
    except (ConfigError, IngestError, FileNotFoundError, ValueError) as exc:
        logger.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())