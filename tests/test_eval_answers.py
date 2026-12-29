import json

import pytest

from rag import eval_answers as ea
from rag.chunking import chunk_document
from rag.config import ChunkingConfig, load_config
from rag.eval_results import ResultsFile
from rag.llm.base import LLMPermanentError, LLMQuotaExhaustedError, LLMTransientError
from rag.llm.mock import MockLLM
from rag.prompt import NO_ANSWER
from rag.rewrite import REWRITE_SYSTEM_PROMPT

from .helpers import FakeEmbedder, FakeReranker, new_store
from .test_eval_grid import DOC_A, DOC_B, count_words, item


def items():
    return [
        item("a1", "alpha.pdf", "alpha3"),
        item("b1", "beta.pdf", "beta7"),
        item("a2", "alpha.pdf", "alpha9", "follow_up", question="And then?",
             follow_up_of="a1", standalone="What is alpha9?"),
        item("u1", "alpha.pdf", "", "unanswerable", question="What about the weather today?"),
    ]


class ScriptedLLM(MockLLM):
    """Rewrites follow-ups, refuses the weather question, otherwise answers with a citation.
    `script` maps a question text to an exception to raise for it, or to a fixed reply."""

    def __init__(self, script=None):
        super().__init__()
        self.script = script or {}
        self.questions = []

    def generate(self, prompt, system=None):
        self.calls.append((prompt, system))
        if system == REWRITE_SYSTEM_PROMPT:
            self.usage.record(10, 5)
            return "What is alpha9?"
        question = prompt.split("<question>")[-1].split("</question>")[0].strip()
        self.questions.append(question)
        for key, reply in self.script.items():
            if key in question:
                if isinstance(reply, Exception):
                    self.usage.record_failure()
                    raise reply
                self.usage.record(10, 5)
                return reply
        self.usage.record(10, 5)
        return NO_ANSWER if "weather" in question else "It is explained here [1]."


@pytest.fixture
def setup(tmp_path):
    cfg = load_config()
    cfg.chunking = ChunkingConfig(chunk_tokens=30, overlap_tokens=5)
    store = new_store(FakeEmbedder())
    for doc in (DOC_A, DOC_B):
        store.add_chunks(ea.SESSION, chunk_document(doc, cfg.chunking, count_words))
    return cfg, store, tmp_path


def make_files(cfg, tmp_path, methods=("hybrid_rerank", "hybrid"), its=None):
    its = its or items()
    return {
        m: ResultsFile(ea.results_path(tmp_path, m), ea.run_header(cfg, m, its)) for m in methods
    }


class CountingReranker(FakeReranker):
    def __init__(self):
        self.calls = 0

    def score(self, question, texts):
        self.calls += 1
        return super().score(question, texts)


def go(setup, llm=None, max_requests=100, its=None, methods=("hybrid_rerank", "hybrid"),
       files=None, run_items=None, reranker=None):
    cfg, store, tmp_path = setup
    its = its or items()
    llm = llm or ScriptedLLM()
    files = files or make_files(cfg, tmp_path, methods, its)
    summary = ea.run_answers(
        run_items or its, store, cfg, llm, reranker or FakeReranker(), files, max_requests,
        progress=lambda _: None, known=its,
    )
    return summary, files, llm


# ---- small pieces ------------------------------------------------------------------------------

def test_questions_are_ordered_standard_then_unanswerable_then_follow_up_keeping_file_order():
    its = [
        item("f1", "alpha.pdf", "x", "follow_up", follow_up_of="s1", standalone="q"),
        item("u1", "alpha.pdf", "", "unanswerable"),
        item("s2", "alpha.pdf", "y"),
        item("s1", "alpha.pdf", "z"),
    ]
    assert [i.item_id for i in ea.order_items(its)] == ["s2", "s1", "u1", "f1"]


def test_the_fingerprint_changes_with_any_edit_and_not_without_one():
    one, two = items(), items()
    assert ea.set_fingerprint(one) == ea.set_fingerprint(two)
    two[0] = item("a1", "alpha.pdf", "alpha4")
    assert ea.set_fingerprint(one) != ea.set_fingerprint(two)


def test_the_header_names_everything_that_changes_the_answers(setup):
    cfg, _, _ = setup
    rerank = ea.run_header(cfg, "hybrid_rerank", items())
    plain = ea.run_header(cfg, "hybrid", items())
    assert rerank["reranker"] == cfg.retrieval.reranker_model and plain["reranker"] == ""
    assert rerank["model"] == cfg.llm.model and rerank["chunk_tokens"] == 30
    assert rerank["question_set"] == ea.set_fingerprint(items())
    assert rerank["method"] == "hybrid_rerank" and plain["method"] == "hybrid"


def test_the_results_file_is_named_after_the_method(tmp_path):
    assert ea.results_path(tmp_path, "hybrid").name == "answers_hybrid.jsonl"


# ---- a full run --------------------------------------------------------------------------------

def test_every_question_is_answered_for_every_method_and_recorded(setup):
    summary, files, llm = go(setup)
    assert summary.asked == 8 and summary.stop_reason == "" and not summary.waiting
    for method, results in files.items():
        assert results.done() == {"a1", "b1", "a2", "u1"}
        a1, u1, a2 = results.get("a1"), results.get("u1"), results.get("a2")
        assert (a1["status"], a1["method"], a1["doc"]) == ("answered", method, "alpha.pdf")
        assert a1["cited"] and a1["sources"] and a1["sources"][0]["text"]
        assert isinstance(a1["context_hit_rank"], int) and a1["context_hit_rank"] >= 1
        assert u1["status"] == "abstained" and u1["context_hit_rank"] is None
        assert a2["history_used"] is True and a2["standalone_question"] == "What is alpha9?"
        assert a2["usage"]["requests"] == 2 and a1["usage"]["requests"] == 1
        assert a1["usage"]["input_tokens"] == 10 and a1["usage"]["output_tokens"] == 5
    assert summary.requests == 10  # 3 single-request questions + a 2-request follow-up, twice
    assert (summary.input_tokens, summary.output_tokens) == (100, 50)
    assert summary.unmeasured == 0


def test_a_follow_up_is_retrieved_with_its_rewritten_form(setup):
    _, _, llm = go(setup, methods=("hybrid",))
    assert "What is alpha9?" in llm.questions and "And then?" not in llm.questions


def test_only_the_reranking_method_uses_the_reranker(setup):
    plain, rerank = CountingReranker(), CountingReranker()
    go(setup, methods=("hybrid",), reranker=plain)
    cfg, store, tmp_path = setup
    go(setup, methods=("hybrid_rerank",), reranker=rerank,
       files=make_files(cfg, tmp_path / "other", ("hybrid_rerank",)))
    assert plain.calls == 0 and rerank.calls == 4


def test_a_finished_run_is_not_repeated(setup):
    cfg, store, tmp_path = setup
    go(setup)
    summary, _, llm = go(setup)
    assert summary.asked == 0 and llm.calls == [] and summary.requests == 0


# ---- the request budget ------------------------------------------------------------------------

def test_the_budget_stops_the_run_and_a_second_run_finishes_without_repeats(setup):
    cfg, store, tmp_path = setup
    files = make_files(cfg, tmp_path)
    summary, _, llm = go(setup, max_requests=3, files=files)
    assert summary.stop_reason == "budget" and summary.requests == 3
    # questions go one at a time for all methods, so both methods are equally far along
    assert files["hybrid_rerank"].done() == {"a1", "b1"} and files["hybrid"].done() == {"a1"}
    again, files2, llm2 = go(setup, max_requests=100, files=make_files(cfg, tmp_path))
    assert again.stop_reason == ""
    assert all(len(f) == 4 for f in files2.values())
    assert len(llm.calls) + len(llm2.calls) == 10  # nothing was asked twice


def test_a_two_request_follow_up_does_not_start_when_only_one_request_is_left(setup):
    cfg, store, tmp_path = setup
    # 3 standard-or-unanswerable questions x 1 method = 3 requests, the follow-up needs 2 more
    summary, files, llm = go(setup, max_requests=4, methods=("hybrid",))
    assert summary.stop_reason == "budget"
    assert files["hybrid"].done() == {"a1", "b1", "u1"}
    assert summary.requests == 3


def test_a_follow_up_without_history_needs_one_request(setup):
    cfg, store, tmp_path = setup
    its = items()
    files = make_files(cfg, tmp_path, ("hybrid",), its)
    files["hybrid"].add({"item_id": "a1", "status": "uncited", "text": "no cite"})
    summary, files, llm = go(setup, max_requests=1, methods=("hybrid",), files=files,
                             run_items=[its[2]])
    assert files["hybrid"].get("a2")["history_used"] is False
    assert summary.requests == 1 and summary.stop_reason == ""


# ---- history of a follow-up --------------------------------------------------------------------

def test_a_follow_up_waits_for_its_earlier_question(setup):
    cfg, store, tmp_path = setup
    its = items()
    summary, files, llm = go(setup, run_items=[its[2]], methods=("hybrid",))
    assert summary.waiting == ["a2/hybrid: waiting for a1"]
    assert llm.calls == [] and files["hybrid"].done() == set()
    assert not summary.stop_reason


def test_an_earlier_answer_from_an_earlier_run_is_used_as_history(setup):
    cfg, store, tmp_path = setup
    its = items()
    files = make_files(cfg, tmp_path, ("hybrid",), its)
    files["hybrid"].add({"item_id": "a1", "status": "answered", "text": "Six [1]."})
    summary, files, llm = go(setup, run_items=[its[2]], methods=("hybrid",), files=files)
    rec = files["hybrid"].get("a2")
    assert rec["history_used"] is True and summary.requests == 2
    rewrite_prompt = next(p for p, s in llm.calls if s == REWRITE_SYSTEM_PROMPT)
    assert "Six" in rewrite_prompt and "What is alpha3?" in rewrite_prompt


def test_an_answer_the_app_would_not_remember_is_not_history(setup):
    cfg, store, tmp_path = setup
    llm = ScriptedLLM({"alpha3": "An answer with no citation at all."})
    _, files, _ = go(setup, llm=llm, methods=("hybrid",))
    assert files["hybrid"].get("a1")["status"] == "uncited"
    assert files["hybrid"].get("a2")["history_used"] is False
    assert files["hybrid"].get("a2")["usage"]["requests"] == 1


# ---- failures ----------------------------------------------------------------------------------

def test_the_daily_quota_stops_the_run_and_saves_only_finished_answers(setup):
    llm = ScriptedLLM({"beta7": LLMQuotaExhaustedError("daily quota")})
    summary, files, _ = go(setup, llm=llm, methods=("hybrid",))
    assert summary.stop_reason == "quota"
    assert files["hybrid"].done() == {"a1"}


def test_a_temporary_error_is_not_saved_and_the_run_goes_on(setup):
    llm = ScriptedLLM({"beta7": LLMTransientError("503")})
    summary, files, _ = go(setup, llm=llm, methods=("hybrid",))
    assert summary.transient == ["b1/hybrid"]
    assert files["hybrid"].done() == {"a1", "a2", "u1"}
    cfg, store, tmp_path = setup
    again, files2, _ = go(setup, files=make_files(cfg, tmp_path, ("hybrid",)))
    assert files2["hybrid"].done() == {"a1", "b1", "a2", "u1"} and not again.transient


def test_a_permanent_error_is_a_saved_result_and_is_not_retried(setup):
    llm = ScriptedLLM({"beta7": LLMPermanentError("blocked by the safety filter")})
    summary, files, _ = go(setup, llm=llm, methods=("hybrid",))
    rec = files["hybrid"].get("b1")
    assert rec["status"] == "error" and "safety filter" in rec["error"]
    assert rec["sources"] == [] and rec["context_hit_rank"] is None
    assert summary.asked == 4 and not summary.transient
    again, _, llm2 = go(setup, methods=("hybrid",), files=files)
    assert llm2.calls == []


def test_a_follow_up_whose_earlier_question_failed_runs_without_history(setup):
    llm = ScriptedLLM({"alpha3": LLMPermanentError("blocked")})
    _, files, _ = go(setup, llm=llm, methods=("hybrid",))
    assert files["hybrid"].get("a1")["status"] == "error"
    assert files["hybrid"].get("a2")["history_used"] is False


def test_bad_arguments_are_rejected(setup):
    cfg, store, tmp_path = setup
    with pytest.raises(ValueError):
        go(setup, max_requests=0)


# ---- status lines and the command line ---------------------------------------------------------

def test_status_lines_count_what_is_done_by_status(setup):
    cfg, store, tmp_path = setup
    _, files, _ = go(setup, methods=("hybrid",))
    line = ea.status_lines(files, items())[0]
    assert line.startswith("hybrid: 4 of 4 questions done")
    assert "3 answered" in line and "1 abstained" in line


def test_status_lines_for_an_empty_file(setup):
    cfg, store, tmp_path = setup
    files = make_files(cfg, tmp_path, ("hybrid",))
    assert ea.status_lines(files, items()) == ["hybrid: 0 of 4 questions done (nothing yet)"]


def test_plan_mode_lists_the_work_without_loading_anything(tmp_path, capsys):
    code = ea.main(["--runs-dir", str(tmp_path), "--plan"])
    out = capsys.readouterr().out
    assert code == 0
    assert "84 (question, method) pairs to do" in out
    assert "at most 60 requests" in out
    header = json.loads((tmp_path / "answers_hybrid.jsonl").read_text("utf-8").splitlines()[0])
    assert header["_header"]["method"] == "hybrid"


def test_plan_mode_with_a_subset_and_one_method(tmp_path, capsys):
    code = ea.main(["--runs-dir", str(tmp_path), "--plan", "--only", "a01", "a02",
                    "--methods", "bm25", "--max-requests", "5"])
    out = capsys.readouterr().out
    assert code == 0 and "2 (question, method) pairs" in out and "at most 5 requests" in out
    assert (tmp_path / "answers_bm25.jsonl").is_file()
    assert not (tmp_path / "answers_hybrid.jsonl").exists()


def test_an_unknown_question_id_is_an_error(tmp_path):
    assert ea.main(["--runs-dir", str(tmp_path), "--plan", "--only", "zz99"]) == 1


def test_a_results_file_from_another_run_is_an_error_not_silently_mixed(tmp_path):
    path = ea.results_path(tmp_path, "hybrid")
    path.write_text(json.dumps({"_header": {"method": "hybrid", "model": "old"}}) + "\n", "utf-8")
    assert ea.main(["--runs-dir", str(tmp_path), "--plan", "--methods", "hybrid"]) == 1


@pytest.mark.parametrize("bad", ["0", "-3", "x"])
def test_the_request_budget_must_be_a_positive_number(bad):
    with pytest.raises(SystemExit):
        ea.main(["--max-requests", bad])


# ---- where the passage was among the excerpts the model saw ------------------------------------

def _answer(*sources):
    from rag.answer import Answer
    from rag.prompt import Source

    shown = [Source(n, f"c{n}", "d", name, 1, text) for n, (name, text) in enumerate(sources, 1)]
    return Answer("x", "answered", sources=shown)


def test_context_rank_is_the_place_of_the_first_excerpt_with_the_passage():
    it = item("a1", "alpha.pdf", "needle phrase")
    answer = _answer(("alpha.pdf", "nothing"), ("beta.pdf", "a needle phrase"),
                     ("alpha.pdf", "has the NEEDLE\nphrase"), ("alpha.pdf", "needle phrase too"))
    assert ea.context_rank(answer, it) == 3  # the same words in another document do not count


def test_context_rank_is_none_when_the_passage_was_not_shown():
    it = item("a1", "alpha.pdf", "needle phrase")
    assert ea.context_rank(_answer(("alpha.pdf", "only needle")), it) is None
    assert ea.context_rank(_answer(), it) is None


def test_an_unanswerable_question_never_has_a_context_rank():
    it = item("u1", "alpha.pdf", "", "unanswerable")
    assert ea.context_rank(_answer(("alpha.pdf", "anything at all")), it) is None
