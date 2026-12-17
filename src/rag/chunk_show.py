"""Inspect chunking of a PDF: python -m rag.chunk_show path\\to\\file.pdf [--index N]"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from rag.chunking import chunk_document
from rag.config import ConfigError, load_config
from rag.ingest.pdf import IngestError, parse_pdf_file
from rag.logging_setup import setup_logging
from rag.tokens import make_token_counter

logger = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Show how a PDF is chunked")
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--index", type=int, default=5, help="chunk whose text to print")
    args = parser.parse_args(argv)

    setup_logging()
    try:
        cfg = load_config()
        doc = parse_pdf_file(args.pdf, cfg.limits)
        counter = make_token_counter(cfg.embeddings.model_name)
        chunks = chunk_document(doc, cfg.chunking, counter)
    except (ConfigError, IngestError, FileNotFoundError) as exc:
        logger.error("%s", exc)
        return 1

    sizes = [c.token_count for c in chunks]
    low, avg, high = min(sizes), sum(sizes) // len(sizes), max(sizes)
    print(f"chunks={len(chunks)} tokens min/avg/max={low}/{avg}/{high}")    
    print(f"limit: {cfg.chunking.chunk_tokens} tokens, overlap {cfg.chunking.overlap_tokens}")
    if 0 <= args.index < len(chunks):
        chunk = chunks[args.index]
        where = f"page {chunk.page_number}, {chunk.token_count} tokens"
        print(f"--- chunk {chunk.chunk_index} ({where}) ---")
        print(chunk.text)
    return 0


if __name__ == "__main__":
    sys.exit(main())