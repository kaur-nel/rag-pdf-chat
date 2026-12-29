import json

import pytest

from rag.config import load_config
from rag.eval_answers import results_path, run_header
from rag.eval_judge import JudgeError, build_prompt, main, parse_verdict
from rag.eval_results import ResultsFile
from rag.eval_set import EvalItem
from rag.llm.base import LLMQuotaExhaustedError
from rag.llm.mock import MockLLM

GOOD = json.dumps(
    {"correctness": "correct", "faithfulness": "supported", "relevance": "relevant", "reason": "ok"}
)
# built directly: the file loader demands 30+ questions
ITEMS = [
    EvalItem("q1", "standard", "a.pdf", "How many?", "Six.", ("six",)),
    EvalItem("u1", "unanswerable", "a.pdf", "What else?", "", ()),
]


def _record(item_id, status, rank):
    return {
        "item_id": item_id, "status": status, "text": "Six [1].", "context_hit_rank": rank,
        "sources": [{"number": 1, "text": "six layers"}],
        "cited": [{"number": 1}] if status == "answered" else [], "invalid_citations": [],
        "usage": {"input_tokens": 100, "output_tokens": 10},
    }


@pytest.fixture
def paths(tmp_path, monkeypatch):
    set_path = tmp_path / "set.json"
    items = list(ITEMS)
    monkeypatch.setattr("rag.eval_judge.load_items", lambda path: items)
    answers = ResultsFile(
        results_path(tmp_path, "hybrid"), run_header(load_config(), "hybrid", items)
    )
    answers.add(_record("q1", "answered", 2))
    answers.add(_record("u1", "abstained", None))
    args = ["--set", str(set_path), "--runs-dir", str(tmp_path),
            "--docs-dir", str(tmp_path / "docs"), "--methods", "hybrid"]
    return tmp_path, args, items


def test_parse_verdict_accepts_fenced_json():
    assert parse_verdict(f"```json\n{GOOD}\n```")["correctness"] == "correct"


@pytest.mark.parametrize("reply", ["no json", "{bad}", '{"correctness": "great"}'])
def test_parse_verdict_rejects_bad_replies(reply):
    with pytest.raises(JudgeError):
        parse_verdict(reply)


def test_prompt_holds_reference_and_excerpts(paths):
    _, _, items = paths
    prompt = build_prompt(items[0], _record("q1", "answered", 1))
    assert "Six." in prompt and "six layers" in prompt


def test_report_is_written_and_second_run_calls_nothing(paths):
    tmp, args, _ = paths
    llm = MockLLM([GOOD])
    assert main(args, llm) == 0
    result = json.loads((tmp / "docs" / "evaluation.json").read_text(encoding="utf-8"))
    hybrid = result["methods"]["hybrid"]
    assert hybrid["answerable_fully_correct"]["n"] == 1
    assert hybrid["correct_refusals"]["n"] == 1
    assert hybrid["context_mrr"] == 0.5
    assert main(args, llm) == 0
    assert len(llm.calls) == 1  # the refusal is not judged, the judgment is reused


@pytest.mark.parametrize("failure", ["not json", LLMQuotaExhaustedError("quota")])
def test_no_report_until_everything_is_judged(paths, failure):
    tmp, args, _ = paths
    assert main(args, MockLLM([failure])) == 2
    assert not (tmp / "docs" / "evaluation.md").exists()


def test_missing_answers_file_fails(paths):
    _, args, _ = paths
    assert main([*args[:-1], "dense"], MockLLM()) == 1
