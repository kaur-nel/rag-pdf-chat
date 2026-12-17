"""Inspect how a PDF is parsed: python -m rag.ingest.show path\\to\\file.pdf [--page N]"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from rag.config import ConfigError, load_config
from rag.ingest.pdf import IngestError, parse_pdf_file
from rag.logging_setup import setup_logging

logger = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Show how a PDF is parsed")
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--page", type=int, default=1, help="page whose text to preview")
    args = parser.parse_args(argv)

    setup_logging()
    try:
        cfg = load_config()
        doc = parse_pdf_file(args.pdf, cfg.limits)
    except (ConfigError, IngestError, FileNotFoundError) as exc:
        logger.error("%s", exc)
        return 1

    print(f"doc_id={doc.doc_id} file={doc.filename} pages={doc.num_pages} chars={doc.total_chars}")
    print(f"pages without text: {list(doc.empty_pages)}")
    for page in doc.pages:
        if page.page_number == args.page:
            print(f"--- page {page.page_number} (first 500 chars) ---")
            print(page.text[:500])
    return 0


if __name__ == "__main__":
    sys.exit(main())