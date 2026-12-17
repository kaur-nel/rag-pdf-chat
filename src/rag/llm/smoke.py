"""Live check that the configured LLM provider works: python -m rag.llm.smoke"""
from __future__ import annotations

import logging
import sys

from rag.config import ConfigError, load_config
from rag.llm.base import LLMError
from rag.llm.factory import build_provider
from rag.logging_setup import setup_logging

logger = logging.getLogger(__name__)


def main() -> int:
    setup_logging()
    try:
        cfg = load_config()
        provider = build_provider(cfg)
        print(f"provider={provider.name} model={cfg.llm.model}")
        answer = provider.generate("Reply with exactly one word: ready", system="Be terse.")
        print("generate:", answer)
        print("stream: ", end="")
        for chunk in provider.stream("Count from 1 to 5, separated by spaces."):
            print(chunk, end="", flush=True)
        print()
    except (ConfigError, LLMError) as exc:
        logger.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())