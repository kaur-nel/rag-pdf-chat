import pytest

from rag.config import load_config
from rag.retrieval import Retriever, build_retriever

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
    build_retriever(cfg, store)
    assert created == []

    cfg.retrieval.method = "hybrid_rerank"
    retriever = build_retriever(cfg, store)
    assert created == [cfg.retrieval.reranker_model]
    assert retriever.search(s, "apples oranges")