import json

import pytest

from rag.eval_results import ResultsFile, ResultsFileError

HEADER = {"config": "hybrid_rerank", "model": "m1"}


def make(tmp_path, header=HEADER):
    return ResultsFile(tmp_path / "out" / "r.jsonl", header)


def test_a_new_file_gets_a_header_and_no_records(tmp_path):
    rf = make(tmp_path)
    assert len(rf) == 0
    first = (tmp_path / "out" / "r.jsonl").read_text(encoding="utf-8").splitlines()
    assert json.loads(first[0]) == {"_header": HEADER}
    assert len(first) == 1


def test_records_survive_a_restart_and_mark_items_done(tmp_path):
    rf = make(tmp_path)
    rf.add({"item_id": "a01", "status": "answered", "text": "naïve → ok"})
    rf.add({"item_id": "a02", "status": "abstained"})
    again = make(tmp_path)
    assert again.done() == {"a01", "a02"}
    assert again.get("a01")["text"] == "naïve → ok"
    assert again.get("zzz") is None


def test_a_later_record_for_the_same_item_replaces_the_earlier_one(tmp_path):
    rf = make(tmp_path)
    rf.add({"item_id": "a01", "v": 1})
    rf.add({"item_id": "a01", "v": 2})
    assert make(tmp_path).get("a01")["v"] == 2
    assert len(make(tmp_path)) == 1


def test_a_cut_off_last_line_is_ignored_and_the_next_write_is_clean(tmp_path):
    rf = make(tmp_path)
    rf.add({"item_id": "a01", "v": 1})
    with rf.path.open("a", encoding="utf-8") as handle:
        handle.write('{"item_id": "a02", "v": ')  # killed mid-write, no newline
    again = make(tmp_path)
    assert again.done() == {"a01"}
    assert again.damaged_lines == 1
    again.add({"item_id": "a02", "v": 2})
    third = make(tmp_path)
    assert third.done() == {"a01", "a02"}
    assert third.get("a02")["v"] == 2


def test_a_file_from_another_configuration_is_refused(tmp_path):
    make(tmp_path).add({"item_id": "a01"})
    with pytest.raises(ResultsFileError, match="different run"):
        make(tmp_path, {"config": "hybrid", "model": "m1"})


def test_a_file_without_a_header_is_refused_not_adopted(tmp_path):
    path = tmp_path / "r.jsonl"
    path.write_text('{"item_id": "a01"}\n', encoding="utf-8")
    with pytest.raises(ResultsFileError):
        ResultsFile(path, HEADER)


def test_an_empty_existing_file_is_started_fresh(tmp_path):
    path = tmp_path / "r.jsonl"
    path.write_text("", encoding="utf-8")
    rf = ResultsFile(path, HEADER)
    rf.add({"item_id": "a01"})
    assert ResultsFile(path, HEADER).done() == {"a01"}


BAD_RECORDS = [{}, {"item_id": ""}, {"item_id": 5}, {"item_id": "a", "_header": 1}]


@pytest.mark.parametrize("record", BAD_RECORDS)
def test_bad_records_are_rejected_and_nothing_is_written(tmp_path, record):
    rf = make(tmp_path)
    before = rf.path.read_text(encoding="utf-8")
    with pytest.raises(ValueError):
        rf.add(record)
    assert rf.path.read_text(encoding="utf-8") == before
    assert len(rf) == 0


def test_lines_that_are_not_objects_or_lack_a_key_are_counted_as_damaged(tmp_path):
    rf = make(tmp_path)
    rf.add({"item_id": "a01"})
    with rf.path.open("a", encoding="utf-8") as handle:
        handle.write("[1, 2]\n" + '{"no_key": 1}\n' + "\n")
    again = make(tmp_path)
    assert again.done() == {"a01"}
    assert again.damaged_lines == 2


def test_records_keep_their_order_and_unicode(tmp_path):
    rf = make(tmp_path)
    for i in range(5):
        rf.add({"item_id": f"q{i}", "text": "ü" * i})
    assert [r["item_id"] for r in make(tmp_path).records()] == [f"q{i}" for i in range(5)]
