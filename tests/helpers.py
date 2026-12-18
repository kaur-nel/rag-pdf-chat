"""Shared test doubles: a deterministic embedder, a fake reranker and chunk builders."""
import math
import re
import zlib
from uuid import uuid4

import chromadb
from chromadb.config import Settings

from rag.chunking import Chunk
from rag.store import VectorStore


class FakeEmbedder:
    """Deterministic bag-of-words vectors, so tests need no model download."""

    def __init__(self) -> None:
        self.batch_sizes: list[int] = []

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.batch_sizes.append(len(texts))
        out = []
        for text in texts:
            vec = [0.0] * 64
            for word in re.findall(r"[a-z]+", text.lower()):
                vec[zlib.crc32(word.encode()) % 64] += 1.0
            norm = math.sqrt(sum(x * x for x in vec)) or 1.0
            out.append([x / norm for x in vec])
        return out


class FakeReranker:
    """Scores a text by how many distinct query words it contains."""

    def score(self, question: str, texts: list[str]) -> list[float]:
        words = set(re.findall(r"[a-z]+", question.lower()))
        return [float(len(words & set(re.findall(r"[a-z]+", t.lower())))) for t in texts]


def make_chunks(doc_id: str, filename: str, texts: list[str]) -> list[Chunk]:
    return [
        Chunk(
            chunk_id=f"{doc_id}:{i}", doc_id=doc_id, filename=filename,
            page_number=i + 1, chunk_index=i, text=text, token_count=len(text.split()),
        )
        for i, text in enumerate(texts)
    ]


def new_store(embedder=None, batch_size: int = 64) -> VectorStore:
    client = chromadb.EphemeralClient(settings=Settings(anonymized_telemetry=False))
    return VectorStore(embedder or FakeEmbedder(), client=client, batch_size=batch_size)


def sid() -> str:
    """A unique session id: the in-memory Chroma client is shared across tests."""
    return f"t{uuid4().hex[:12]}"