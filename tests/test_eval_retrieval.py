import json

import pytest

from rag.eval_retrieval import (
    first_relevant_rank,
    is_relevant,
    load_questions,
    normalize,
    summarise,
)
from rag.store import RetrievedChunk


def chunk(text: str) -> RetrievedChunk:
    return RetrievedChunk("d:0", "d", "f.pdf", 1, text, 0.0)


def test_normalize_collapses_case_and_whitespace():
    assert normalize("  Multi-Head \n Attention ") == "multi-head attention"


def test_relevance_requires_all_phrases():
    text = "We add Positional\nEncodings to the input embeddings."
    assert is_relevant(text, ("positional encodings",))
    assert is_relevant(text, ("positional encodings", "input embeddings"))
    assert not is_relevant(text, ("positional encodings", "label smoothing"))


def test_first_relevant_rank_is_one_based_or_none():
    chunks = [chunk("nothing"), chunk("the answer is here"), chunk("answer again")]
    assert first_relevant_rank(chunks, ("answer",)) == 2
    assert first_relevant_rank(chunks, ("missing phrase",)) is None
    assert first_relevant_rank([], ("answer",)) is None


def test_summarise_counts_hits_and_mrr():
    stats = summarise([1, 3, None, 6])
    assert stats["hit@1"] == 1
    assert stats["hit@3"] == 2
    assert stats["hit@5"] == 2
    assert stats["mrr"] == pytest.approx((1 + 1 / 3 + 0 + 1 / 6) / 4)


def test_summarise_empty_is_zero():
    assert summarise([])["mrr"] == 0.0


def write(tmp_path, data):
    path = tmp_path / "q.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_load_questions_valid(tmp_path):
    path = write(tmp_path, [{"id": "q1", "question": " Why? ", "must_contain": ["because"]}])
    [q] = load_questions(path)
    assert (q.qid, q.question, q.must_contain) == ("q1", "Why?", ("because",))


@pytest.mark.parametrize(
    "bad",
    [
        {},
        [],
        [{"id": "q1", "question": "Why?"}],
        [{"id": "q1", "question": "Why?", "must_contain": []}],
        [{"id": "q1", "question": "Why?", "must_contain": [""]}],
        [{"id": "q1", "question": "  ", "must_contain": ["x"]}],
        [{"id": "q1", "question": "A?", "must_contain": ["x"]},
         {"id": "q1", "question": "B?", "must_contain": ["y"]}],
    ],
)
def test_load_questions_rejects_bad_files(tmp_path, bad):
    with pytest.raises(ValueError):
        load_questions(write(tmp_path, bad))


def test_load_questions_rejects_invalid_json_and_missing_file(tmp_path):
    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError):
        load_questions(broken)
    with pytest.raises(FileNotFoundError):
        load_questions(tmp_path / "missing.json")