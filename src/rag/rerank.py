"""Cross-encoder reranking: scores (question, chunk) pairs jointly."""
from __future__ import annotations

import logging
from typing import Protocol

logger = logging.getLogger(__name__)


class Reranker(Protocol):
    def score(self, question: str, texts: list[str]) -> list[float]:
        """Return one relevance score per text (higher is more relevant)."""


class CrossEncoderReranker:
    """Runs a sentence-transformers CrossEncoder on CPU."""

    def __init__(self, model_name: str, batch_size: int = 16) -> None:
        from sentence_transformers import CrossEncoder  # heavy import; keep lazy

        logger.info("Loading reranker model %s", model_name)
        self._model = CrossEncoder(model_name, device="cpu", max_length=512)
        self._batch_size = batch_size

    def score(self, question: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        pairs = [(question, text) for text in texts]
        scores = self._model.predict(
            pairs, batch_size=self._batch_size, show_progress_bar=False
        )
        return [float(s) for s in scores]