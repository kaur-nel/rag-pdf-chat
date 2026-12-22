"""Persistent vector store (ChromaDB), one collection per chat session."""
from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings

from rag.chunking import Chunk
from rag.embeddings import TextEmbedder

logger = logging.getLogger(__name__)

_SESSION_ID = re.compile(r"^[A-Za-z0-9_-]{1,50}$")


@dataclass(frozen=True)
class IndexedDocument:
    doc_id: str
    filename: str
    num_chunks: int


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    doc_id: str
    filename: str
    page_number: int
    text: str
    score: float  # meaning depends on the retrieval method (cosine, BM25, fused or reranker score)


@dataclass(frozen=True)
class DenseResult:
    """Dense search hits plus the vectors that MMR needs."""

    hits: list[RetrievedChunk]
    vectors: list[list[float]]  # one stored vector per hit, same order
    query_vector: list[float]


def _hit(chunk_id: str, text: str, meta: dict[str, Any], score: float) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        doc_id=meta["doc_id"],
        filename=meta["filename"],
        page_number=int(meta["page_number"]),
        text=text,
        score=score,
    )


class VectorStore:
    def __init__(
        self,
        embedder: TextEmbedder,
        persist_dir: Path | None = None,
        client: Any | None = None,
        batch_size: int = 64,
    ) -> None:
        if client is None:
            if persist_dir is None:
                raise ValueError("Provide persist_dir or a Chroma client")
            Path(persist_dir).mkdir(parents=True, exist_ok=True)
            client = chromadb.PersistentClient(
                path=str(persist_dir), settings=Settings(anonymized_telemetry=False)
            )
        self._client = client
        self._embedder = embedder
        self._batch_size = batch_size

    @staticmethod
    def _name(session_id: str) -> str:
        if not _SESSION_ID.fullmatch(session_id or ""):
            raise ValueError("session_id must be 1-50 letters, digits, '_' or '-'")
        return f"session_{session_id}"

    def _collection(self, session_id: str) -> Any:
        return self._client.get_or_create_collection(
            self._name(session_id),
            metadata={"hnsw:space": "cosine"},
            embedding_function=None,  # we always supply our own vectors
        )

    def has_document(self, session_id: str, doc_id: str) -> bool:
        found = self._collection(session_id).get(
            where={"doc_id": doc_id}, include=["metadatas"], limit=1
        )
        return bool(found["ids"])

    def add_chunks(self, session_id: str, chunks: list[Chunk]) -> int:
        """Index one document's chunks. Returns chunks added (0 if already indexed)."""
        if not chunks:
            return 0
        doc_ids = {c.doc_id for c in chunks}
        if len(doc_ids) != 1:
            raise ValueError("add_chunks takes the chunks of exactly one document")
        doc_id = chunks[0].doc_id

        if self.has_document(session_id, doc_id):
            logger.info("Document %s already indexed in this session; skipping", doc_id)
            return 0

        collection = self._collection(session_id)
        try:
            for start in range(0, len(chunks), self._batch_size):
                batch = chunks[start : start + self._batch_size]
                collection.upsert(
                    ids=[c.chunk_id for c in batch],
                    embeddings=self._embedder.embed([c.text for c in batch]),
                    documents=[c.text for c in batch],
                    metadatas=[
                        {
                            "doc_id": c.doc_id,
                            "filename": c.filename,
                            "page_number": c.page_number,
                            "chunk_index": c.chunk_index,
                            "token_count": c.token_count,
                        }
                        for c in batch
                    ],
                )
        except Exception:
            # Never leave a half-indexed document: a retry would be skipped as "already indexed".
            collection.delete(where={"doc_id": doc_id})
            raise
        logger.info("Indexed %d chunks of document %s", len(chunks), doc_id)
        return len(chunks)

    def list_documents(self, session_id: str) -> list[IndexedDocument]:
        metas = self._collection(session_id).get(include=["metadatas"])["metadatas"]
        counts: dict[str, int] = {}
        names: dict[str, str] = {}
        for meta in metas:
            counts[meta["doc_id"]] = counts.get(meta["doc_id"], 0) + 1
            names[meta["doc_id"]] = meta["filename"]
        docs = [IndexedDocument(d, names[d], n) for d, n in counts.items()]
        return sorted(docs, key=lambda d: (d.filename, d.doc_id))

    def get_all_chunks(self, session_id: str) -> list[RetrievedChunk]:
        """Every chunk of the session in document order (score is 0.0), for keyword indexing."""
        data = self._collection(session_id).get(include=["documents", "metadatas"])
        chunks = [
            (meta["doc_id"], int(meta["chunk_index"]), _hit(cid, text, meta, 0.0))
            for cid, text, meta in zip(
                data["ids"], data["documents"], data["metadatas"], strict=True
            )
        ]
        chunks.sort(key=lambda item: (item[0], item[1]))
        return [chunk for _, _, chunk in chunks]

    def corpus_signature(self, session_id: str) -> str:
        """Changes whenever the set of chunks in the session changes."""
        ids = sorted(self._collection(session_id).get(include=[])["ids"])
        digest = hashlib.sha1("|".join(ids).encode("utf-8")).hexdigest()[:16]
        return f"{len(ids)}:{digest}"

    def delete_document(self, session_id: str, doc_id: str) -> int:
        """Remove one document's chunks. Returns how many were removed."""
        collection = self._collection(session_id)
        before = collection.count()
        collection.delete(where={"doc_id": doc_id})
        return before - collection.count()

    def delete_session(self, session_id: str) -> None:
        name = self._name(session_id)
        if name in [c.name for c in self._client.list_collections()]:
            self._client.delete_collection(name)

    def list_sessions(self) -> list[str]:
        """Ids of every session that has a collection, sorted."""
        prefix = self._name("x")[:-1]  # "session_"
        names = (c.name for c in self._client.list_collections())
        return sorted(name[len(prefix):] for name in names if name.startswith(prefix))

    @staticmethod
    def _check_query(question: str, top_k: int) -> str:
        if not question or not question.strip():
            raise ValueError("question must be non-empty")
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        return question.strip()

    def search_candidates(self, session_id: str, question: str, n: int) -> DenseResult:
        """Dense similarity search that also returns stored vectors (needed for MMR)."""
        question = self._check_query(question, n)
        collection = self._collection(session_id)
        if collection.count() == 0:
            return DenseResult(hits=[], vectors=[], query_vector=[])
        [query_vector] = self._embedder.embed([question])
        result = collection.query(
            query_embeddings=[query_vector],
            n_results=n,
            include=["documents", "metadatas", "distances", "embeddings"],
        )
        hits = [
            _hit(cid, text, meta, 1.0 - float(dist))
            for cid, text, meta, dist in zip(
                result["ids"][0],
                result["documents"][0],
                result["metadatas"][0],
                result["distances"][0],
                strict=True,
            )
        ]
        vectors = [[float(x) for x in vec] for vec in result["embeddings"][0]]
        return DenseResult(hits=hits, vectors=vectors, query_vector=list(query_vector))

    def search(self, session_id: str, question: str, top_k: int) -> list[RetrievedChunk]:
        """Plain similarity search (cosine)."""
        return self.search_candidates(session_id, question, top_k).hits