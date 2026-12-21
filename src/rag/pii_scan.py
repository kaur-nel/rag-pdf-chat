"""Check a PDF for possible personal data without indexing it or calling any model:
python -m rag.pii_scan file.pdf [--show]

By default only counts and page numbers are printed. --show also prints each match, to check
false positives on your own file; do not paste that output anywhere.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from rag.config import ConfigError, load_config
from rag.ingest.pdf import IngestError, parse_pdf_file
from rag.logging_setup import setup_logging
from rag.pii import describe_findings, find_matches, scan_pages

logger = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Scan a PDF for possible personal data")
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--show", action="store_true", help="also print every match")
    args = parser.parse_args(argv)

    setup_logging()
    try:
        cfg = load_config()
        doc = parse_pdf_file(args.pdf, cfg.limits)
    except (ConfigError, IngestError, FileNotFoundError) as exc:
        logger.error("%s", exc)
        return 1

    findings = scan_pages(doc.pages)
    print(f"{doc.filename}: {doc.num_pages} pages")
    if not findings:
        print("no possible personal data found")
        return 0
    print(describe_findings(findings))
    if args.show:
        for page in doc.pages:
            for hit in find_matches(page.text):
                print(f"  page {page.page_number} {hit.kind}: {page.text[hit.start:hit.end]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())