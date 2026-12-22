import copy
import json

import pytest

from rag import eval_set as es
from rag.config import PROJECT_ROOT

from .test_ask import make_pdf

SHIPPED = PROJECT_ROOT / "data" / "eval" / "rag_eval.json"


def std(item_id="q01", doc="a.pdf", phrases=("alpha beta",), **kw):
    base = dict(id=item_id, kind="standard", doc=doc, question="What is alpha?",
                reference="Beta.", must_contain=list(phrases))
    base.update(kw)
    return base


def many(n=es.MIN_QUESTIONS, doc="a.pdf"):
    return [std(f"q{i:02d}", doc) for i in range(n)]


def parse(questions):
    return es.parse_items({"questions": questions})


# ---- the shipped file ---------------------------------------------------------------------

def test_the_shipped_question_set_is_valid_and_balanced():
    items = es.load_items(SHIPPED)
    assert len(items) >= es.MIN_QUESTIONS
    by_kind = {k: sum(i.kind == k for i in items) for k in es.KINDS}
    assert by_kind == {"standard": 30, "follow_up": 6, "unanswerable": 6}
    docs = {i.doc for i in items}
    assert docs == {"attention.pdf", "nist_ai_rmf.pdf", "nist_csf.pdf"}
    for doc in docs:  # every document gets all three kinds
        assert {i.kind for i in items if i.doc == doc} == set(es.KINDS)
    assert len({i.question for i in items}) == len(items)


@pytest.mark.skipif(
    not all((es.DEFAULT_RAW / n).is_file()
            for n in ("attention.pdf", "nist_ai_rmf.pdf", "nist_csf.pdf")),
    reason="the three evaluation PDFs are not in data/raw",
)
def test_every_phrase_is_found_in_the_real_pdfs(capsys):
    assert es.main([]) == 0
    assert "0 problem(s)" in capsys.readouterr().out


# ---- structure checks ---------------------------------------------------------------------

def test_a_valid_small_file_parses():
    items = parse(many())
    assert len(items) == es.MIN_QUESTIONS
    assert items[0].must_contain == ("alpha beta",)


@pytest.mark.parametrize(
    "mutate, message",
    [
        (lambda qs: qs.append(copy.deepcopy(qs[0])), "unique"),
        (lambda qs: qs[0].update(kind="other"), "kind"),
        (lambda qs: qs[0].update(question=" "), "question"),
        (lambda qs: qs[0].update(must_contain=[]), "must_contain"),
        (lambda qs: qs[0].update(reference=""), "reference"),
        (lambda qs: qs[0].update(must_contain=["ok", 3]), "phrases"),
        (lambda qs: qs[0].update(standalone="x"), "follow-ups"),
        (lambda qs: qs[0].update(kind="unanswerable"), "unanswerable"),
        (lambda qs: qs[0].update(kind="follow_up", follow_up_of="nope", standalone="x"),
         "follow_up_of"),
    ],
)
def test_malformed_questions_are_rejected_with_a_clear_message(mutate, message):
    questions = many()
    mutate(questions)
    with pytest.raises(es.EvalSetError, match=message):
        parse(questions)


def test_a_follow_up_must_follow_a_standard_question_of_the_same_document():
    questions = many()
    follow = dict(id="f1", kind="follow_up", doc="b.pdf", question="And then?",
                  standalone="What comes then?", follow_up_of="q00", reference="Gamma.",
                  must_contain=["gamma"])
    with pytest.raises(es.EvalSetError, match="same document"):
        parse([*questions, follow])
    follow["doc"] = "a.pdf"
    assert parse([*questions, follow])[-1].follow_up_of == "q00"
    follow["follow_up_of"] = "f1"  # itself, and not a standard question
    with pytest.raises(es.EvalSetError):
        parse([*questions, follow])


def test_a_follow_up_needs_its_standalone_form():
    questions = many()
    follow = dict(id="f1", kind="follow_up", doc="a.pdf", question="And then?",
                  follow_up_of="q00", reference="Gamma.", must_contain=["gamma"])
    with pytest.raises(es.EvalSetError, match="standalone"):
        parse([*questions, follow])


def test_too_few_questions_are_rejected():
    with pytest.raises(es.EvalSetError, match="30"):
        parse(many(es.MIN_QUESTIONS - 1))


def test_bad_json_and_wrong_shape_are_reported(tmp_path):
    path = tmp_path / "set.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(es.EvalSetError, match="not valid JSON"):
        es.load_items(path)
    with pytest.raises(es.EvalSetError, match="questions"):
        es.parse_items([])


# ---- phrase checks ------------------------------------------------------------------------

def checked(questions, pages_by_doc):
    return es.check_items(parse(questions), pages_by_doc)


def test_phrases_are_found_per_page_ignoring_case_and_line_breaks():
    questions = many()
    questions[0]["must_contain"] = ["alpha beta"]
    result = checked(questions, {"a.pdf": ["nothing here", "Some ALPHA\nbeta text", "alpha beta"]})
    assert result[0].pages == [2, 3]
    assert result[0].problem == ""


def test_a_missing_phrase_is_a_problem():
    questions = many()
    questions[0]["must_contain"] = ["gamma"]
    result = checked(questions, {"a.pdf": ["alpha only"]})
    assert result[0].problem == "a phrase is not in the document"


def test_phrases_split_across_pages_are_flagged():
    questions = many()
    questions[0]["must_contain"] = ["alpha", "omega"]
    result = checked(questions, {"a.pdf": ["alpha", "omega"]})
    assert result[0].in_document and result[0].pages == []
    assert "never on one page" in result[0].problem


def test_a_phrase_that_another_document_also_contains_is_reported():
    questions = many()
    pages = {"a.pdf": ["alpha beta"], "b.pdf": ["Alpha Beta too"]}
    assert checked(questions, pages)[0].also_in == ["b.pdf"]


def test_unanswerable_questions_are_not_looked_up():
    questions = [*many(), dict(id="u1", kind="unanswerable", doc="a.pdf", question="Why?")]
    result = checked(questions, {"a.pdf": ["alpha beta"]})
    assert result[-1].problem == "" and result[-1].pages == []


def test_a_document_that_was_not_given_is_an_error():
    with pytest.raises(es.EvalSetError, match="was not given"):
        checked(many(), {"other.pdf": ["alpha beta"]})


# ---- command line -------------------------------------------------------------------------

def write_set(tmp_path, questions):
    path = tmp_path / "set.json"
    path.write_text(json.dumps({"questions": questions}), encoding="utf-8")
    return path


def test_main_reports_pages_and_succeeds(tmp_path, capsys):
    make_pdf(tmp_path / "a.pdf", ["Intro page text here for the test document.",
                                  "The alpha beta passage is on the second page of it."])
    path = write_set(tmp_path, many())
    assert es.main(["--set", str(path), "--raw", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "30 questions" in out and "0 problem(s)" in out
    assert any(line.startswith("q00") and line.rstrip().endswith("2") for line in out.splitlines())


def test_main_fails_on_a_phrase_that_is_not_in_the_pdf(tmp_path, capsys):
    make_pdf(tmp_path / "a.pdf", ["A page about something else entirely, nothing relevant."])
    path = write_set(tmp_path, many())
    assert es.main(["--set", str(path), "--raw", str(tmp_path)]) == 1
    assert "PROBLEM" in capsys.readouterr().out


def test_main_fails_cleanly_when_a_pdf_is_missing(tmp_path):
    path = write_set(tmp_path, many())
    assert es.main(["--set", str(path), "--raw", str(tmp_path)]) == 1


def test_main_fails_cleanly_on_a_bad_question_file(tmp_path):
    path = tmp_path / "set.json"
    path.write_text("[]", encoding="utf-8")
    assert es.main(["--set", str(path), "--raw", str(tmp_path)]) == 1