"""Retrieval strategies over the vector store: dense, MMR, BM25, hybrid, and reranking."""
from __future__ import annotations

import math
from dataclasses import replace

from rag.bm25 import BM25Index
from rag.config import AppConfig
from rag.rerank import Reranker
from rag.store import RetrievedChunk, VectorStore

METHODS = ("dense", "dense_mmr", "bm25", "hybrid", "dense_rerank", "hybrid_rerank")
RRF_K = 60  # standard reciprocal-rank-fusion constant


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


def mmr_select(
    query_vector: list[float],
    hits: list[RetrievedChunk],
    vectors: list[list[float]],
    k: int,
    lambda_mult: float,
) -> list[RetrievedChunk]:
    """Maximal marginal relevance: balance similarity to the query against redundancy.

    lambda_mult 1.0 is plain similarity ranking; lower values favour variety.
    Ties go to the earlier (more similar) hit, so the result is deterministic.
    """
    relevance = [_cosine(query_vector, vec) for vec in vectors]

    def value(i: int, selected: list[int]) -> float:
        redundancy = max((_cosine(vectors[i], vectors[j]) for j in selected), default=0.0)
        return lambda_mult * relevance[i] - (1 - lambda_mult) * redundancy

    remaining = list(range(len(hits)))
    chosen: list[int] = []
    while remaining and len(chosen) < k:
        best = max(remaining, key=lambda i: (value(i, chosen), -i))
        chosen.append(best)
        remaining.remove(best)
    return [hits[i] for i in chosen]


def reciprocal_rank_fusion(
    rankings: list[list[str]], k: int = RRF_K
) -> list[tuple[str, float]]:
    """Merge ranked id lists: each id scores sum(1 / (k + rank)). Ids must be unique per list."""
    scores: dict[str, float] = {}
    first_seen: dict[str, int] = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
            first_seen.setdefault(chunk_id, len(first_seen))
    return sorted(scores.items(), key=lambda item: (-item[1], first_seen[item[0]]))


class Retriever:
    def __init__(
        self,
        store: VectorStore,
        reranker: Reranker | None = None,
        candidate_pool: int = 20,
        mmr_lambda: float = 0.5,
        default_method: str = "hybrid",
        default_top_k: int = 5,
    ) -> None:
        if candidate_pool < 1:
            raise ValueError("candidate_pool must be at least 1")
        if not 0.0 <= mmr_lambda <= 1.0:
            raise ValueError("mmr_lambda must be between 0 and 1")
        if default_method not in METHODS:
            raise ValueError(
                f"unknown method '{default_method}'; choose one of {', '.join(METHODS)}"
            )
        if default_method.endswith("_rerank") and reranker is None:
            raise ValueError(f"method '{default_method}' needs a reranker")
        if default_top_k < 1:
            raise ValueError("default_top_k must be at least 1")
        self._default_method = default_method
        self._default_top_k = default_top_k
        self._store = store
        self._reranker = reranker
        self._pool = candidate_pool
        self._mmr_lambda = mmr_lambda
        self._bm25_cache: dict[str, tuple[str, BM25Index, list[RetrievedChunk]]] = {}

    def search(self, session_id: str, question: str) -> list[RetrievedChunk]:
        """Retrieve with the configured default method and number of results."""
        return self.retrieve(session_id, question, self._default_method, self._default_top_k)

    def retrieve(
        self, session_id: str, question: str, method: str, top_k: int
    ) -> list[RetrievedChunk]:
        if method not in METHODS:
            raise ValueError(f"unknown method '{method}'; choose one of {', '.join(METHODS)}")
        if not question or not question.strip():
            raise ValueError("question must be non-empty")
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        if method.endswith("_rerank") and self._reranker is None:
            raise ValueError(f"method '{method}' needs a reranker")

        question = question.strip()
        pool = max(self._pool, top_k)
        if method == "dense":
            return self._store.search(session_id, question, top_k)
        if method == "dense_mmr":
            result = self._store.search_candidates(session_id, question, pool)
            return mmr_select(
                result.query_vector, result.hits, result.vectors, top_k, self._mmr_lambda
            )
        if method == "bm25":
            return self._bm25_ranked(session_id, question, top_k)
        if method == "hybrid":
            return self._hybrid(session_id, question, pool)[:top_k]
        if method == "dense_rerank":
            candidates = self._store.search(session_id, question, pool)
            return self._rerank(question, candidates)[:top_k]
        candidates = self._hybrid(session_id, question, pool)[:pool]  # hybrid_rerank
        return self._rerank(question, candidates)[:top_k]

    def _bm25_corpus(self, session_id: str) -> tuple[BM25Index, list[RetrievedChunk]]:
        signature = self._store.corpus_signature(session_id)
        cached = self._bm25_cache.get(session_id)
        if cached is not None and cached[0] == signature:
            return cached[1], cached[2]
        chunks = self._store.get_all_chunks(session_id)
        index = BM25Index([chunk.text for chunk in chunks])
        self._bm25_cache[session_id] = (signature, index, chunks)
        return index, chunks

    def _bm25_ranked(self, session_id: str, question: str, n: int) -> list[RetrievedChunk]:
        index, chunks = self._bm25_corpus(session_id)
        scores = index.scores(question)
        order = sorted((i for i, s in enumerate(scores) if s > 0), key=lambda i: (-scores[i], i))
        return [replace(chunks[i], score=scores[i]) for i in order[:n]]

    def _hybrid(self, session_id: str, question: str, pool: int) -> list[RetrievedChunk]:
        dense = self._store.search(session_id, question, pool)
        lexical = self._bm25_ranked(session_id, question, pool)
        fused = reciprocal_rank_fusion(
            [[c.chunk_id for c in dense], [c.chunk_id for c in lexical]]
        )
        by_id = {c.chunk_id: c for c in lexical}
        by_id.update({c.chunk_id: c for c in dense})
        return [replace(by_id[chunk_id], score=score) for chunk_id, score in fused]

    def _rerank(self, question: str, candidates: list[RetrievedChunk]) -> list[RetrievedChunk]:
        if not candidates:
            return []
        assert self._reranker is not None  # checked in retrieve()
        scores = self._reranker.score(question, [c.text for c in candidates])
        if len(scores) != len(candidates):
            raise RuntimeError("reranker returned the wrong number of scores")
        order = sorted(range(len(candidates)), key=lambda i: (-scores[i], i))
        return [replace(candidates[i], score=scores[i]) for i in order]


def build_reranker(cfg: AppConfig) -> Reranker | None:
    """Load the reranker if the configured method uses one, else None. Loading takes seconds,
    so long-lived programs build it once and pass it on."""
    if not cfg.retrieval.method.endswith("_rerank"):
        return None
    from rag.rerank import CrossEncoderReranker  # loads a model, so only when configured

    return CrossEncoderReranker(cfg.retrieval.reranker_model)


def build_retriever(
    cfg: AppConfig, store: VectorStore, reranker: Reranker | None = None
) -> Retriever:
    """Build the retriever described by the config. A reranker that is passed in is reused;
    otherwise one is loaded, but only if the configured method needs it."""
    if reranker is None:
        reranker = build_reranker(cfg)
    return Retriever(
        store,
        reranker,
        candidate_pool=cfg.retrieval.candidate_pool,
        mmr_lambda=cfg.retrieval.mmr_lambda,
        default_method=cfg.retrieval.method,
        default_top_k=cfg.retrieval.top_k,
    )