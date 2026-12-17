"""Logging setup shared by all entry points."""
from __future__ import annotations

import logging


def setup_logging(level: str = "INFO") -> None:
    """Configure root logging once with a consistent format."""
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    for noisy in ("httpx", "httpx2", "httpcore", "huggingface_hub", "google_genai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)