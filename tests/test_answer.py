import pytest

from rag.answer import (
    NO_DOCUMENTS_MESSAGE,
    AnswerService,
    AnswerStream,
    QuestionError,
    build_answer,
    build_answer_service,
)
from rag.config import load_config
from rag.llm.base import LLMPermanentError, LLMProvider, LLMTransientError
from rag.llm.mock import MockLLM
from rag.prompt import NO_ANSWER, SYSTEM_PROMPT, Source
from rag.retrieval import Retriever

from .helpers import make_chunks, new_store, sid

TEXTS = ["apples oranges orchard harvest", "rockets orbit moon launch", "rivers lakes water flow"]


def src(n: int, doc: str = "d", name: str = "a.pdf", page: int | None = None) -> Source:
    return Source(n, f"{doc}:{n}", doc, name, page or n, f"text {n}")


SOURCES = [src(1), src(2), src(3)]


def service(llm, max_chars: int = 1000, docs: bool = True):
    store, s = new_store(), sid()
    if docs:
        store.add_chunks(s, make_chunks("d1", "a.pdf", TEXTS))
    retriever = Retriever(store, default_method="bm25", default_top_k=3)
    return AnswerService(retriever, store, llm, max_question_chars=max_chars), s


# ---- build_answer: classification and citation checking ------------------------------------

def test_answered_maps_markers_to_file_and_page():
    a = build_answer("Apples grow [1]. Rockets fly [3].", SOURCES)
    assert a.status == "answered" and a.grounded
    got = [(c.number, c.filename, c.page_number) for c in a.citations]
    assert got == [(1, "a.pdf", 1), (3, "a.pdf", 3)]
    assert a.sources == SOURCES


def test_citations_follow_first_mention_and_are_not_repeated():
    a = build_answer("A [2]. B [1][2]. C [2].", SOURCES)
    assert [c.number for c in a.citations] == [2, 1]


def test_invalid_numbers_are_dropped_from_citations_and_text():
    a = build_answer("A is true [1]. B is true [9].", SOURCES)
    assert a.status == "answered"
    assert [c.number for c in a.citations] == [1]
    assert a.invalid_citations == [9]
    assert "9" not in a.text and a.text == "A is true [1]. B is true."


def test_markers_with_commas_and_ranges_are_understood():
    a = build_answer("A [1, 2]. B [2-3].", SOURCES)
    assert [c.number for c in a.citations] == [1, 2, 3]
    assert a.text == "A [1, 2]. B [2-3]."


def test_mixed_valid_and_invalid_in_one_marker_keeps_the_valid_part():
    a = build_answer("A [1, 9].", SOURCES)
    assert a.text == "A [1]." and a.invalid_citations == [9]
    assert [c.number for c in a.citations] == [1]


def test_only_invalid_citations_means_uncited():
    a = build_answer("A is true [7].", SOURCES)
    assert a.status == "uncited" and not a.grounded
    assert a.citations == [] and a.invalid_citations == [7] and a.text == "A is true."


def test_no_citations_means_uncited():
    a = build_answer("Apples grow in orchards.", SOURCES)
    assert a.status == "uncited" and a.citations == []


@pytest.mark.parametrize(
    "text",
    [
        NO_ANSWER,
        "  i don\u2019t know based on the documents  ",
        "**I don't know based on the documents.**",
    ],
)
def test_the_exact_refusal_is_an_abstention(text):
    a = build_answer(text, SOURCES)
    assert a.status == "abstained" and a.text == NO_ANSWER and a.citations == []


def test_refusal_with_a_citation_is_ungrounded():
    a = build_answer(f"{NO_ANSWER} [1]", SOURCES)
    assert a.status == "ungrounded" and a.citations == [] and not a.grounded


def test_refusal_followed_by_an_answer_is_ungrounded():
    a = build_answer(f"{NO_ANSWER} But apples grow in orchards.", SOURCES)
    assert a.status == "ungrounded"
    assert "apples" in a.text


def test_empty_text_is_an_error():
    with pytest.raises(LLMPermanentError):
        build_answer("   ", SOURCES)


def test_cited_pages_are_unique_per_document_and_page():
    sources = [src(1, "d1", "a.pdf", 4), src(2, "d1", "a.pdf", 4), src(3, "d2", "a.pdf", 4)]
    a = build_answer("A [1]. B [2]. C [3].", sources)
    assert len(a.citations) == 3
    assert a.cited_pages == [("a.pdf", 4), ("a.pdf", 4)]  # two different documents, same name


# ---- AnswerService.ask ----------------------------------------------------------------------

def test_ask_sends_prompt_and_system_text_and_returns_a_checked_answer():
    llm = MockLLM(["Apples grow in an orchard [1]."])
    svc, s = service(llm)
    a = svc.ask(s, "  Where do apples grow?  ")
    assert a.status == "answered" and a.citations[0].page_number == 1
    prompt, system = llm.calls[0]
    assert system == SYSTEM_PROMPT
    assert "<question>\nWhere do apples grow?\n</question>" in prompt
    assert '<excerpt n="1" file="a.pdf" page="1">' in prompt


def test_no_documents_means_no_llm_call():
    llm = MockLLM()
    svc, s = service(llm, docs=False)
    a = svc.ask(s, "anything")
    assert a.status == "no_documents" and a.text == NO_DOCUMENTS_MESSAGE
    assert llm.calls == []


def test_no_retrieval_hits_means_no_llm_call():
    llm = MockLLM()
    svc, s = service(llm)
    a = svc.ask(s, "zzzz qqqq")
    assert a.status == "no_results" and a.text == NO_ANSWER
    assert llm.calls == []


@pytest.mark.parametrize("bad", ["", "   \n", None])
def test_empty_question_is_rejected_before_anything_else(bad):
    llm = MockLLM()
    svc, s = service(llm)
    with pytest.raises(QuestionError):
        svc.ask(s, bad)
    assert llm.calls == []


def test_over_long_question_is_rejected():
    llm = MockLLM()
    svc, s = service(llm, max_chars=20)
    with pytest.raises(QuestionError, match="limit is 20"):
        svc.ask(s, "apples " * 10)
    assert llm.calls == []
    assert svc.ask(s, "apples").status in {"answered", "uncited", "abstained", "ungrounded"}


def test_question_is_checked_even_when_there_are_no_documents():
    svc, s = service(MockLLM(), docs=False)
    with pytest.raises(QuestionError):
        svc.ask(s, "")


def test_llm_errors_surface_unchanged():
    svc, s = service(MockLLM([LLMTransientError("rate limited")]))
    with pytest.raises(LLMTransientError, match="rate limited"):
        svc.ask(s, "apples")


def test_empty_llm_reply_is_a_permanent_error():
    svc, s = service(MockLLM([""]))
    with pytest.raises(LLMPermanentError):
        svc.ask(s, "apples")


def test_same_page_numbers_in_two_documents_stay_distinct():
    store, s = new_store(), sid()
    store.add_chunks(s, make_chunks("d1", "a.pdf", ["apples orchard"]))
    store.add_chunks(s, make_chunks("d2", "b.pdf", ["apples market"]))
    svc = AnswerService(Retriever(store, default_method="bm25", default_top_k=2), store,
                        MockLLM(["Both mention apples [1][2]."]))
    a = svc.ask(s, "apples")
    assert {(c.doc_id, c.filename, c.page_number) for c in a.citations} == {
        ("d1", "a.pdf", 1), ("d2", "b.pdf", 1)
    }


def test_build_answer_service_follows_the_config():
    store, s = new_store(), sid()
    store.add_chunks(s, make_chunks("d1", "a.pdf", TEXTS))
    svc = build_answer_service(load_config(), store, MockLLM(["Apples [1]."]))
    assert svc.ask(s, "apples oranges").status == "answered"


# ---- AnswerService.ask_stream ---------------------------------------------------------------

def test_stream_yields_text_and_then_exposes_the_checked_answer():
    svc, s = service(MockLLM(["Apples grow in orchards [1] and [9]."]))
    stream = svc.ask_stream(s, "apples")
    with pytest.raises(RuntimeError):
        _ = stream.result
    text = "".join(stream)
    assert "orchards" in text
    assert stream.result.status == "answered"
    assert stream.result.invalid_citations == [9]
    assert stream.error is None and not stream.result.partial


def test_stream_with_nothing_to_answer_from_yields_the_message_once():
    llm = MockLLM()
    svc, s = service(llm, docs=False)
    stream = svc.ask_stream(s, "anything")
    assert list(stream) == [NO_DOCUMENTS_MESSAGE]
    assert stream.result.status == "no_documents" and llm.calls == []


def test_stream_validates_the_question_immediately():
    svc, s = service(MockLLM())
    with pytest.raises(QuestionError):
        svc.ask_stream(s, " ")


class BreaksMidStream(LLMProvider):
    name = "breaks"

    def generate(self, prompt, system=None):
        raise NotImplementedError

    def stream(self, prompt, system=None):
        yield "Apples grow in orchards [1]. Rockets "
        raise LLMTransientError("connection dropped")


def test_stream_that_breaks_midway_gives_a_partial_answer_and_the_error():
    svc, s = service(BreaksMidStream())
    stream = svc.ask_stream(s, "apples")
    text = "".join(stream)
    assert text.startswith("Apples grow")
    assert isinstance(stream.error, LLMTransientError)
    assert stream.result.partial and not stream.result.grounded
    assert stream.result.citations[0].number == 1


def test_stream_failing_before_any_text_raises():
    svc, s = service(MockLLM([LLMTransientError("rate limited")]))
    with pytest.raises(LLMTransientError):
        list(svc.ask_stream(s, "apples"))


def test_a_finished_stream_cannot_be_replayed():
    stream = AnswerStream.resolved(build_answer("A [1].", SOURCES))
    assert list(stream) == ["A [1]."]
    assert list(stream) == []
    assert stream.result.status == "answered"