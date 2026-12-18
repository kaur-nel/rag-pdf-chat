import pytest

from rag.retrieval import METHODS, Retriever, mmr_select, reciprocal_rank_fusion
from rag.store import RetrievedChunk

from .helpers import FakeReranker, make_chunks, new_store, sid

CORPUS = [
    "apples oranges orchard harvest",
    "apples oranges orchard harvest season",
    "apples juice factory",
    "rockets launch satellites into orbit",
    "bananas ripen in warm tropical weather",
]


def indexed(texts=CORPUS, **kwargs):
    store = new_store()
    session = sid()
    store.add_chunks(session, make_chunks("d1", "x.pdf", texts))
    retriever = Retriever(store, reranker=FakeReranker(), **kwargs)
    return store, retriever, session


def ids(chunks):
    return [c.chunk_id for c in chunks]


def test_dense_matches_store_search():
    store, retriever, s = indexed()
    assert ids(retriever.retrieve(s, "apples oranges", "dense", 3)) == ids(
        store.search(s, "apples oranges", 3)
    )


def test_mmr_prefers_variety_over_a_near_duplicate():
    _, retriever, s = indexed(mmr_lambda=0.5)
    dense = ids(retriever.retrieve(s, "apples oranges", "dense", 2))
    mmr = ids(retriever.retrieve(s, "apples oranges", "dense_mmr", 2))
    assert dense == ["d1:0", "d1:1"]
    assert mmr == ["d1:0", "d1:2"]


def test_mmr_with_lambda_one_keeps_dense_order():
    _, retriever, s = indexed(mmr_lambda=1.0)
    assert ids(retriever.retrieve(s, "apples oranges", "dense_mmr", 3)) == ids(
        retriever.retrieve(s, "apples oranges", "dense", 3)
    )


def test_mmr_select_handles_empty_input():
    assert mmr_select([1.0, 0.0], [], [], 3, 0.5) == []


def test_bm25_finds_exact_keyword():
    _, retriever, s = indexed()
    hits = retriever.retrieve(s, "satellites", "bm25", 3)
    assert ids(hits) == ["d1:3"]
    assert hits[0].score > 0


def test_bm25_returns_nothing_without_keyword_overlap():
    _, retriever, s = indexed()
    assert retriever.retrieve(s, "what is the", "bm25", 3) == []
    assert retriever.retrieve(s, "zebra", "bm25", 3) == []


def test_rrf_rewards_agreement_and_breaks_ties_by_first_list():
    assert [i for i, _ in reciprocal_rank_fusion([["a", "b", "c"], ["b", "a", "d"]])] == [
        "a", "b", "c", "d",
    ]
    assert reciprocal_rank_fusion([["x", "y"], ["z", "y"]])[0][0] == "y"
    assert reciprocal_rank_fusion([]) == []


def test_hybrid_returns_unique_chunks_from_both_signals():
    _, retriever, s = indexed()
    hits = retriever.retrieve(s, "apples satellites", "hybrid", 5)
    assert len(set(ids(hits))) == len(hits)
    assert "d1:3" in ids(hits)  # found by keyword search
    assert {"d1:0", "d1:2"} & set(ids(hits))  # found by dense search


def test_rerank_reorders_candidates_and_replaces_scores():
    _, retriever, s = indexed()
    hits = retriever.retrieve(s, "apples oranges orchard", "dense_rerank", 3)
    scores = [h.score for h in hits]
    assert scores == sorted(scores, reverse=True)
    assert scores[0] == 3.0
    assert hits[0].text.startswith("apples oranges orchard")


def test_hybrid_rerank_runs_end_to_end():
    _, retriever, s = indexed()
    hits = retriever.retrieve(s, "satellites orbit", "hybrid_rerank", 2)
    assert hits[0].chunk_id == "d1:3"


def test_rerank_methods_need_a_reranker():
    store, s = new_store(), sid()
    store.add_chunks(s, make_chunks("d1", "x.pdf", CORPUS))
    retriever = Retriever(store)
    with pytest.raises(ValueError, match="reranker"):
        retriever.retrieve(s, "apples", "dense_rerank", 3)
    assert retriever.retrieve(s, "apples", "dense", 3)


def test_bad_arguments_rejected():
    _, retriever, s = indexed()
    with pytest.raises(ValueError, match="unknown method"):
        retriever.retrieve(s, "apples", "magic", 3)
    with pytest.raises(ValueError):
        retriever.retrieve(s, "   ", "dense", 3)
    with pytest.raises(ValueError):
        retriever.retrieve(s, "apples", "dense", 0)
    with pytest.raises(ValueError):
        Retriever(new_store(), candidate_pool=0)
    with pytest.raises(ValueError):
        Retriever(new_store(), mmr_lambda=1.5)


@pytest.mark.parametrize("method", METHODS)
def test_empty_session_returns_nothing(method):
    retriever = Retriever(new_store(), reranker=FakeReranker())
    assert retriever.retrieve(sid(), "apples", method, 3) == []


@pytest.mark.parametrize("method", METHODS)
def test_top_k_larger_than_corpus_gives_unique_results(method):
    _, retriever, s = indexed()
    hits = retriever.retrieve(s, "apples oranges satellites", method, 50)
    assert len(hits) <= len(CORPUS)
    assert len(set(ids(hits))) == len(hits)


@pytest.mark.parametrize("method", METHODS)
def test_results_are_deterministic(method):
    _, retriever, s = indexed()
    first = retriever.retrieve(s, "apples oranges", method, 4)
    second = retriever.retrieve(s, "apples oranges", method, 4)
    assert first == second


def test_keyword_index_refreshes_after_documents_change():
    store, retriever, s = indexed()
    assert retriever.retrieve(s, "glaciers", "bm25", 3) == []
    store.add_chunks(s, make_chunks("d2", "ice.pdf", ["glaciers melt slowly"]))
    assert ids(retriever.retrieve(s, "glaciers", "bm25", 3)) == ["d2:0"]
    store.delete_document(s, "d2")
    assert retriever.retrieve(s, "glaciers", "bm25", 3) == []


def test_get_all_chunks_is_ordered_and_scored_zero():
    store, s = new_store(), sid()
    store.add_chunks(s, make_chunks("d2", "b.pdf", ["bravo one", "bravo two"]))
    store.add_chunks(s, make_chunks("d1", "a.pdf", ["alpha one", "alpha two"]))
    chunks = store.get_all_chunks(s)
    assert ids(chunks) == ["d1:0", "d1:1", "d2:0", "d2:1"]
    assert all(isinstance(c, RetrievedChunk) and c.score == 0.0 for c in chunks)


def test_corpus_signature_changes_with_content():
    store, s = new_store(), sid()
    assert store.corpus_signature(s) == store.corpus_signature(s)
    empty = store.corpus_signature(s)
    store.add_chunks(s, make_chunks("d1", "a.pdf", ["alpha one"]))
    one = store.corpus_signature(s)
    store.delete_document(s, "d1")
    store.add_chunks(s, make_chunks("d2", "b.pdf", ["bravo one"]))
    assert len({empty, one, store.corpus_signature(s)}) == 3


def test_search_candidates_returns_aligned_vectors():
    store, _, s = indexed()
    result = store.search_candidates(s, "apples", 3)
    assert len(result.hits) == len(result.vectors) == 3
    assert len(result.query_vector) == 64
    assert all(len(v) == 64 for v in result.vectors)