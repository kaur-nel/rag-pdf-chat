"""Local text embeddings with sentence-transformers."""
from __future__ import annotations

import logging
from typing import Protocol

from rag.config import ConfigError

logger = logging.getLogger(__name__)


class TextEmbedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one unit-length vector per input text."""


class SentenceTransformerEmbedder:
    """Runs the embedding model on CPU. Vectors are normalised, so cosine == dot product."""

    def __init__(
        self, model_name: str, expected_max_seq_length: int, batch_size: int = 32
    ) -> None:
        from sentence_transformers import SentenceTransformer  # heavy import; keep lazy

        logger.info("Loading embedding model %s", model_name)
        self._model = SentenceTransformer(model_name, device="cpu")
        actual = self._model.max_seq_length
        if actual != expected_max_seq_length:
            raise ConfigError(
                f"Embedding model reads {actual} tokens but the config says "
                f"{expected_max_seq_length}; fix embeddings.max_seq_length and the chunk size"
            )
        self._batch_size = batch_size

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self._model.encode(
            texts,
            batch_size=self._batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return vectors.tolist()