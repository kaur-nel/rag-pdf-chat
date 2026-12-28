import json

import pytest

from rag import eval_grid as g
from rag.chunking import Chunk
from rag.eval_set import EvalItem
from rag.ingest.pdf import PageText, ParsedDocument
from rag.retrieval import METHODS
from rag.store import RetrievedChunk

from .helpers import FakeEmbedder, FakeReranker, new_store


def count_words(text: str) -> int:
    return len(text.split())


def make_doc(name: str, sentences: list[str], per_page: int = 6) -> ParsedDocument:
    pages = tuple(
        PageText(n + 1, " ".join(sentences[i:i + per_page]))
        for n, i in enumerate(range(0, len(sentences), per_page))
    )
    return ParsedDocument(name[:2] * 8, name, len(pages), pages, ())


def sentences(tag: str, n: int = 18) -> list[str]:
    return [
        f"The {tag} section number {i} explains the idea of {tag}{i} with several plain words."
        for i in range(n)
    ]


def item(item_id, doc, phrase, kind="standard", question=None, **kw):
    answerable = kind != "unanswerable"
    return EvalItem(
        item_id, kind, doc, question or f"What is {phrase}?", "ref" if answerable else "",
        (phrase,) if answerable else (), kw.get("follow_up_of", ""), kw.get("standalone", ""),
    )


DOC_A = make_doc("alpha.pdf", sentences("alpha"))
DOC_B = make_doc("beta.pdf", [*sentences("beta"), "A shared marker phrase zebra appears here."])
DOC_A_SHARED = make_doc("alpha.pdf", [*sentences("alpha"), "A shared marker phrase zebra appears."])


def items():
    return [
        item("a1", "alpha.pdf", "alpha3"),
        item("b1", "beta.pdf", "beta7"),
        item("a2", "alpha.pdf", "alpha9", "follow_up", question="And then?",
             follow_up_of="a1", standalone="What is alpha9?"),
        item("u1", "alpha.pdf", "", "unanswerable", question="What about the weather today?"),
    ]


def run(items_=None, docs=(DOC_A, DOC_B), sizes=(60,), methods=METHODS, reranker="fake"):
    """`reranker` is "fake" (the default test double) or None for no reranker."""
    reranker = FakeReranker() if reranker == "fake" else reranker
    emb = FakeEmbedder()
    return g.run_grid(
        items_ or items(), list(docs), lambda: new_store(emb), count_words,
        list(sizes), list(methods), reranker,
    )


# ---- small pieces -------------------------------------------------------------------------

def test_overlap_is_a_fifth_of_the_size_and_never_zero():
    assert [g.overlap_for(s) for s in (128, 200, 254)] == [26, 40, 51]
    assert g.overlap_for(2) == 1


def test_queries_cover_answerable_questions_and_both_forms_of_a_follow_up():
    queries = g.build_queries(items())
    assert [(q.key, q.variant, q.headline) for q in queries] == [
        ("a1", "standard", True), ("b1", "standard", True),
        ("a2", "standalone", True), ("a2:raw", "raw", False),
    ]
    assert queries[2].text == "What is alpha9?" and queries[3].text == "And then?"


def chunk(filename, text):
    return Chunk("x:0", "x", filename, 1, 0, text, len(text.split()))


def test_a_hit_needs_the_right_document_and_all_phrases():
    it = item("a1", "alpha.pdf", "marker phrase")
    assert g.is_hit(chunk("alpha.pdf", "has the MARKER\nphrase in it"), it)
    assert not g.is_hit(chunk("beta.pdf", "has the marker phrase in it"), it)
    assert not g.is_hit(chunk("alpha.pdf", "only marker here"), it)


def test_first_hit_rank_is_one_based_and_none_when_absent():
    it = item("a1", "alpha.pdf", "needle")
    found = [RetrievedChunk("1", "d", "alpha.pdf", 1, t, 0.0) for t in ("x", "a needle", "needle")]
    assert g.first_hit_rank(found, it) == 2
    assert g.first_hit_rank(found[:1], it) is None


def test_a_phrase_cut_by_a_chunk_boundary_is_unreachable():
    it = item("a1", "alpha.pdf", "one two three four")
    assert g.unreachable_items([it], [chunk("alpha.pdf", "one two"),
                                      chunk("alpha.pdf", "three four")]) == ["a1"]
    assert g.unreachable_items([it], [chunk("alpha.pdf", "x one two three four y")]) == []
    un = item("u1", "alpha.pdf", "", "unanswerable")
    assert g.unreachable_items([un], []) == []  # unanswerable questions are never "unreachable"


def test_tally_counts_hits_at_each_k_and_the_mean_reciprocal_rank():
    ranks = {"a": 1, "b": 3, "c": None, "d": 8}
    t = g.tally(ranks, ["a", "b", "c", "d"])
    assert (t["n"], t["hit@1"], t["hit@3"], t["hit@5"], t["hit@8"]) == (4, 1, 2, 2, 3)
    assert t["mrr"] == pytest.approx((1 + 1 / 3 + 1 / 8) / 4)
    assert g.tally({}, [])["mrr"] == 0.0


# ---- the grid -----------------------------------------------------------------------------

def test_every_method_finds_a_unique_phrase_in_the_right_document():
    grid, queries = run()
    assert grid.skipped_methods == []
    assert {c.method for c in grid.cells} == set(METHODS)
    bm25 = grid.cell(60, "bm25")
    assert bm25.ranks["a1"] == 1 and bm25.ranks["b1"] == 1 and bm25.ranks["a2"] == 1
    assert grid.cell(60, "hybrid").ranks["a1"] is not None
    assert all(c.ms_per_query >= 0 for c in grid.cells)
    assert g.scored_keys(grid, queries, 60) == ["a1", "b1", "a2"]
    assert g.scored_keys(grid, queries, 60, headline=False) == ["a2:raw"]


def test_a_phrase_found_only_in_another_document_does_not_count():
    it = [item("a1", "alpha.pdf", "marker phrase zebra", question="marker phrase zebra")]
    grid, _ = run(it, docs=(DOC_A, DOC_B), methods=("bm25",))
    assert grid.sizes[60].unreachable == ["a1"]  # only beta.pdf holds the phrase
    grid, _ = run(it, docs=(DOC_A_SHARED, DOC_B), methods=("bm25",))
    assert grid.sizes[60].unreachable == []
    assert grid.cell(60, "bm25").ranks["a1"] in (1, 2)  # beta's chunk may rank first


def test_rerank_methods_are_skipped_without_a_reranker():
    grid, _ = run(reranker=None)
    assert sorted(grid.skipped_methods) == ["dense_rerank", "hybrid_rerank"]
    assert {c.method for c in grid.cells} == set(METHODS) - set(grid.skipped_methods)


def test_unknown_methods_are_rejected():
    with pytest.raises(ValueError, match="unknown method"):
        run(methods=("bm25", "nope"))


def test_each_size_gets_its_own_index_and_counts():
    grid, _ = run(sizes=(30, 60, 120), methods=("bm25",))
    counts = [grid.sizes[s].chunks for s in (30, 60, 120)]
    assert counts[0] > counts[1] > counts[2]
    assert grid.sizes[30].overlap == 6
    assert sum(grid.sizes[30].chunks_per_doc.values()) == counts[0]
    assert len(grid.cells) == 3


def test_unreachable_questions_are_left_out_of_that_sizes_totals():
    tight = [make_doc("alpha.pdf", ["one two three four five six seven eight nine ten."])]
    it = [item("a1", "alpha.pdf", "one two three four five six seven eight nine ten")]
    grid, queries = g.run_grid(
        it, tight, lambda: new_store(FakeEmbedder()), count_words, [3], ["bm25"], None
    )
    assert grid.sizes[3].unreachable == ["a1"]
    assert g.scored_keys(grid, queries, 3) == []


def test_top1_similarity_is_recorded_for_every_question_at_the_size_nearest_200():
    grid, _ = run(sizes=(60, 190, 400), methods=("bm25",))
    assert grid.top1_size == 190
    assert set(grid.top1_dense) == {"a1", "b1", "a2", "u1"}
    assert all(-1.0 <= v <= 1.0 for v in grid.top1_dense.values())


# ---- report -------------------------------------------------------------------------------

META = {"embedding_model": "fake", "max_seq_length": "256", "candidate_pool": "20",
        "default_method": "hybrid"}


def test_best_cell_prefers_hit_rate_then_mrr_then_smaller_size():
    grid, queries = run(sizes=(60, 120), methods=("bm25", "dense"))
    best = g.best_cell(grid, queries)
    assert best is not None
    assert best.method == "bm25"
    t = g.tally(best.ranks, g.scored_keys(grid, queries, best.size))
    assert t["hit@5"] == t["n"]


def test_a_tie_goes_to_the_smaller_chunk_size_then_the_earlier_method():
    grid = g.GridResult()
    for size in (120, 60):
        grid.sizes[size] = g.SizeInfo(size, 1, 10, {}, [])
    for size, method in ((120, "bm25"), (60, "hybrid"), (60, "bm25")):
        grid.cells.append(g.Cell(size, method, {"a1": 2, "b1": None}, 1.0))
    queries = g.build_queries([item("a1", "alpha.pdf", "x"), item("b1", "beta.pdf", "y")])
    best = g.best_cell(grid, queries)
    assert (best.size, best.method) == (60, "bm25")  # bm25 comes before hybrid in METHODS


def test_the_report_has_every_section_and_no_unrun_numbers():
    grid, queries = run(sizes=(60, 190), reranker=None)
    text = g.render_report(grid, queries, items(), META)
    for heading in ("# Retrieval evaluation", "## Setup", "## All methods, chunk sizes and top-k",
                    "## Best configuration by hit@5", "### Per document",
                    "## Current app default", "## Follow-up questions: raw vs rewritten",
                    "## Top-1 dense similarity"):
        assert heading in text
    assert "**Not run:** dense_rerank, hybrid_rerank" in text
    assert "| hybrid | 190 |" in text and "| hybrid_rerank |" not in text
    assert "3 answerable (2 standard, 1 follow-ups" in text
    assert "1 unanswerable questions are not scored here" in text


def test_the_json_dump_round_trips():
    grid, _ = run(methods=("bm25", "hybrid"))
    data = json.loads(json.dumps(g.grid_json(grid, META)))
    assert data["cells"][0]["ranks"]["a1"] == 1
    assert data["sizes"]["60"]["chunks"] == grid.sizes[60].chunks
    assert data["meta"]["embedding_model"] == "fake"


# ---- command line -------------------------------------------------------------------------

def test_main_rejects_chunk_sizes_the_embedding_model_cannot_read():
    assert g.main(["--sizes", "300"]) == 1
    assert g.main(["--sizes", "5"]) == 1


def test_main_fails_cleanly_when_a_pdf_is_missing(tmp_path):
    assert g.main(["--raw", str(tmp_path), "--out-dir", str(tmp_path)]) == 1