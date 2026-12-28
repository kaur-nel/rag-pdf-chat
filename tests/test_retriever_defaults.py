import pytest

from rag.config import load_config
from rag.retrieval import Retriever, build_reranker, build_retriever

from .helpers import FakeReranker, make_chunks, new_store, sid

TEXTS = ["apples oranges orchard harvest", "apples oranges orchard harvest season", "rockets orbit"]


def indexed_store():
    store, s = new_store(), sid()
    store.add_chunks(s, make_chunks("d1", "x.pdf", TEXTS))
    return store, s


def test_search_uses_the_default_method_and_top_k():
    store, s = indexed_store()
    retriever = Retriever(store, default_method="bm25", default_top_k=1)
    assert [c.chunk_id for c in retriever.search(s, "apples oranges")] == ["d1:0"]


def test_constructor_rejects_bad_defaults():
    store = new_store()
    with pytest.raises(ValueError, match="unknown method"):
        Retriever(store, default_method="magic")
    with pytest.raises(ValueError, match="reranker"):
        Retriever(store, default_method="hybrid_rerank")
    with pytest.raises(ValueError):
        Retriever(store, default_top_k=0)


def test_build_retriever_follows_the_config():
    store, s = indexed_store()
    cfg = load_config()
    hits = build_retriever(cfg, store).search(s, "apples oranges")
    assert hits
    assert len(hits) <= cfg.retrieval.top_k


def test_reranker_is_loaded_only_when_configured(monkeypatch):
    created: list[str] = []

    def fake_reranker(name):
        created.append(name)
        return FakeReranker()

    monkeypatch.setattr("rag.rerank.CrossEncoderReranker", fake_reranker)
    store, s = indexed_store()
    cfg = load_config()
    cfg.retrieval.method = "hybrid"
    build_retriever(cfg, store)
    assert created == []

    cfg.retrieval.method = "hybrid_rerank"
    retriever = build_retriever(cfg, store)
    assert created == [cfg.retrieval.reranker_model]
    assert retriever.search(s, "apples oranges")

# ---- sharing one reranker ----------------------------------------------------------------------

def test_a_reranker_that_is_passed_in_is_reused_not_reloaded(monkeypatch):
    created: list[str] = []
    monkeypatch.setattr(
        "rag.rerank.CrossEncoderReranker", lambda name: created.append(name) or FakeReranker()
    )
    store, s = indexed_store()
    cfg = load_config()
    cfg.retrieval.method = "hybrid_rerank"
    shared = FakeReranker()
    assert build_retriever(cfg, store, shared)._reranker is shared
    assert created == []


def test_build_reranker_is_none_for_methods_without_reranking(monkeypatch):
    created: list[str] = []
    monkeypatch.setattr(
        "rag.rerank.CrossEncoderReranker", lambda name: created.append(name) or FakeReranker()
    )
    cfg = load_config()
    for method in ("dense", "dense_mmr", "bm25", "hybrid"):
        cfg.retrieval.method = method
        assert build_reranker(cfg) is None
    assert created == []
    cfg.retrieval.method = "dense_rerank"
    assert build_reranker(cfg) is not None
    assert created == [cfg.retrieval.reranker_model]


def test_chat_sessions_built_with_the_same_reranker_share_it():
    from rag.chat import build_chat_session
    from rag.llm.mock import MockLLM

    cfg = load_config()
    store, s = indexed_store()
    shared = FakeReranker()
    one = build_chat_session(cfg, store, MockLLM(), s, shared)
    two = build_chat_session(cfg, store, MockLLM(), s, shared)
    assert one._service._retriever._reranker is shared
    assert two._service._retriever._reranker is shared
