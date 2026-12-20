import pytest

from rag.answer import (
    NO_DOCUMENTS_MESSAGE,
    Answer,
    AnswerService,
    AnswerStream,
    QuestionError,
    build_answer,
)
from rag.chat import ChatSession, build_chat_session
from rag.config import load_config
from rag.llm.base import (
    LLMPermanentError,
    LLMProvider,
    LLMQuotaExhaustedError,
    LLMTransientError,
)
from rag.llm.mock import MockLLM
from rag.memory import ConversationMemory
from rag.prompt import NO_ANSWER
from rag.retrieval import Retriever
from rag.rewrite import REWRITE_SYSTEM_PROMPT

from .helpers import make_chunks, new_store, sid
from .test_answer import SOURCES, TEXTS

A1 = "Apples grow in orchards [1]."
A2 = "Oranges grow in the orchard too [1]."
REWRITTEN = "Do oranges grow in the orchard?"


def chat(llm, docs: bool = True, max_chars: int = 1000, turns: int = 6) -> ChatSession:
    store, s = new_store(), sid()
    if docs:
        store.add_chunks(s, make_chunks("d1", "a.pdf", TEXTS))
    retriever = Retriever(store, default_method="bm25", default_top_k=3)
    service = AnswerService(retriever, store, llm, max_question_chars=max_chars)
    return ChatSession(service, llm, ConversationMemory(turns, 500), s, max_chars)


# ---- ask ----------------------------------------------------------------------------------

def test_the_first_question_makes_no_rewrite_call():
    llm = MockLLM([A1])
    session = chat(llm)
    answer = session.ask("  Where do apples grow?  ")
    assert len(llm.calls) == 1
    assert answer.status == "answered"
    assert answer.standalone_question == "Where do apples grow?"
    assert len(session.memory) == 1


def test_a_follow_up_costs_two_calls_and_the_answer_prompt_never_sees_the_history():
    llm = MockLLM([A1, REWRITTEN, A2])
    session = chat(llm)
    session.ask("Where do apples grow?")
    answer = session.ask("What about oranges there?")
    assert len(llm.calls) == 3
    assert llm.calls[1][1] == REWRITE_SYSTEM_PROMPT
    answer_prompt = llm.calls[2][0]
    assert f"<question>\n{REWRITTEN}\n</question>" in answer_prompt
    assert "<history>" not in answer_prompt
    assert "Where do apples grow?" not in answer_prompt
    assert A1.split(" [")[0] not in answer_prompt
    assert answer.standalone_question == REWRITTEN
    assert [t.question for t in session.memory.turns()] == [
        "Where do apples grow?", "What about oranges there?"]


def test_the_rewrite_prompt_carries_the_earlier_turn():
    llm = MockLLM([A1, REWRITTEN, A2])
    session = chat(llm)
    session.ask("Where do apples grow?")
    session.ask("What about oranges there?")
    rewrite_prompt = llm.calls[1][0]
    assert "Where do apples grow?" in rewrite_prompt
    assert "Apples grow in orchards" in rewrite_prompt
    assert "[1]" not in rewrite_prompt


def test_an_unusable_rewrite_falls_back_to_the_original_question():
    llm = MockLLM([A1, "line one\nline two", A2])
    session = chat(llm)
    session.ask("Where do apples grow?")
    answer = session.ask("What about oranges there?")
    assert answer.standalone_question == "What about oranges there?"
    assert answer.status == "answered"


def test_a_failed_rewrite_call_falls_back_and_the_chat_goes_on():
    llm = MockLLM([A1, LLMTransientError("busy"), A2])
    session = chat(llm)
    session.ask("Where do apples grow?")
    answer = session.ask("What about oranges there?")
    assert answer.status == "answered"
    assert answer.standalone_question == "What about oranges there?"
    assert len(llm.calls) == 3


def test_an_exhausted_daily_quota_during_the_rewrite_propagates_and_stores_nothing():
    llm = MockLLM([A1, LLMQuotaExhaustedError("daily limit")])
    session = chat(llm)
    session.ask("Where do apples grow?")
    with pytest.raises(LLMQuotaExhaustedError):
        session.ask("What about oranges there?")
    assert len(session.memory) == 1
    assert len(llm.calls) == 2


@pytest.mark.parametrize("bad", ["", "   \n", None])
def test_a_bad_question_is_rejected_before_any_call(bad):
    llm = MockLLM([A1])
    session = chat(llm)
    session.ask("Where do apples grow?")
    calls = len(llm.calls)
    with pytest.raises(QuestionError):
        session.ask(bad)
    assert len(llm.calls) == calls


def test_an_over_long_question_is_rejected_before_the_rewrite():
    llm = MockLLM([A1])
    session = chat(llm, max_chars=30)
    session.ask("apples")
    with pytest.raises(QuestionError, match="limit is 30"):
        session.ask("apples " * 10)
    assert len(llm.calls) == 1


# ---- what is remembered -------------------------------------------------------------------

def test_an_abstained_turn_is_remembered():
    session = chat(MockLLM([NO_ANSWER]))
    answer = session.ask("apples")
    assert answer.status == "abstained"
    assert [(t.question, t.answer) for t in session.memory.turns()] == [("apples", NO_ANSWER)]


def test_no_documents_is_not_remembered_and_costs_no_call():
    llm = MockLLM()
    session = chat(llm, docs=False)
    answer = session.ask("apples")
    assert (answer.status, answer.text) == ("no_documents", NO_DOCUMENTS_MESSAGE)
    assert answer.standalone_question == "apples"
    assert len(session.memory) == 0 and llm.calls == []


def test_no_results_is_not_remembered_and_costs_no_call():
    llm = MockLLM()
    session = chat(llm)
    assert session.ask("zzzz qqqq").status == "no_results"
    assert len(session.memory) == 0 and llm.calls == []


@pytest.mark.parametrize("reply,status", [("Apples grow.", "uncited"),
                                          (f"{NO_ANSWER} Apples [1].", "ungrounded")])
def test_unverified_answers_are_not_remembered(reply, status):
    session = chat(MockLLM([reply]))
    assert session.ask("apples").status == status
    assert len(session.memory) == 0


@pytest.mark.parametrize("error", [LLMTransientError("busy"), LLMPermanentError("blocked")])
def test_a_failed_answer_call_is_not_remembered(error):
    session = chat(MockLLM([error]))
    with pytest.raises(type(error)):
        session.ask("apples")
    assert len(session.memory) == 0


def test_only_the_last_turns_are_kept():
    llm = MockLLM([A1, REWRITTEN, A2, REWRITTEN, A2])
    session = chat(llm, turns=2)
    for q in ["first apples?", "second oranges?", "third oranges?"]:
        session.ask(q)
    assert [t.question for t in session.memory.turns()] == ["second oranges?", "third oranges?"]


def test_clear_forgets_the_conversation():
    llm = MockLLM([A1, A2])
    session = chat(llm)
    session.ask("Where do apples grow?")
    session.clear()
    assert len(session.memory) == 0
    session.ask("Do oranges grow?")
    assert len(llm.calls) == 2  # no rewrite call after clear


# ---- ask_stream ---------------------------------------------------------------------------

def test_a_streamed_turn_is_stored_only_after_it_finishes():
    session = chat(MockLLM([A1]))
    stream = session.ask_stream("apples")
    assert len(session.memory) == 0
    assert "orchards" in "".join(stream)
    assert len(session.memory) == 1
    assert stream.result.standalone_question == "apples"
    assert stream.result.status == "answered"


def test_a_streamed_follow_up_is_rewritten_first():
    llm = MockLLM([A1, REWRITTEN, A2])
    session = chat(llm)
    session.ask("Where do apples grow?")
    stream = session.ask_stream("What about oranges there?")
    assert len(llm.calls) == 2  # the rewrite has happened, the answer has not been read yet
    list(stream)
    assert len(llm.calls) == 3
    assert stream.result.standalone_question == REWRITTEN
    assert len(session.memory) == 2


def test_an_abandoned_stream_is_not_stored():
    session = chat(MockLLM([A1]))
    stream = session.ask_stream("apples")
    next(iter(stream))
    del stream
    assert len(session.memory) == 0


class BreaksMidStream(LLMProvider):
    name = "breaks"

    def generate(self, prompt, system=None):
        raise NotImplementedError

    def stream(self, prompt, system=None):
        yield "Apples grow in orchards [1]. Rockets "
        raise LLMTransientError("connection dropped")


def test_a_broken_stream_is_not_stored():
    session = chat(BreaksMidStream())
    stream = session.ask_stream("apples")
    list(stream)
    assert stream.result.partial and stream.result.standalone_question == "apples"
    assert len(session.memory) == 0


def test_a_stream_failing_before_any_text_stores_nothing():
    session = chat(MockLLM([LLMTransientError("busy")]))
    with pytest.raises(LLMTransientError):
        list(session.ask_stream("apples"))
    assert len(session.memory) == 0


def test_a_stream_with_nothing_to_answer_from_is_resolved_and_not_stored():
    session = chat(MockLLM(), docs=False)
    stream = session.ask_stream("apples")
    assert list(stream) == [NO_DOCUMENTS_MESSAGE]
    assert stream.result.status == "no_documents"
    assert stream.result.standalone_question == "apples"
    assert len(session.memory) == 0


def test_a_streamed_bad_question_is_rejected_immediately():
    llm = MockLLM()
    session = chat(llm)
    with pytest.raises(QuestionError):
        session.ask_stream("  ")
    assert llm.calls == []


# ---- the hook and the wiring --------------------------------------------------------------

def test_on_finish_runs_once_and_replaces_the_result():
    seen: list[Answer] = []

    def hook(answer: Answer) -> Answer:
        seen.append(answer)
        return build_answer("B [2].", SOURCES)

    stream = AnswerStream.resolved(build_answer("A [1].", SOURCES), hook)
    assert list(stream) == ["A [1]."]
    assert list(stream) == []
    assert len(seen) == 1
    assert stream.result.text == "B [2]."


def test_a_plain_answer_service_leaves_standalone_question_empty():
    store, s = new_store(), sid()
    store.add_chunks(s, make_chunks("d1", "a.pdf", TEXTS))
    svc = AnswerService(Retriever(store, default_method="bm25", default_top_k=3), store,
                        MockLLM([A1]))
    assert svc.ask(s, "apples").standalone_question == ""


def test_build_chat_session_follows_the_config():
    cfg = load_config()
    store, s = new_store(), sid()
    store.add_chunks(s, make_chunks("d1", "a.pdf", TEXTS))
    llm = MockLLM([A1])
    session = build_chat_session(cfg, store, llm, s)
    assert session.ask("apples oranges").status == "answered"
    for i in range(cfg.memory.max_turns + 2):
        session.memory.add(f"q{i}", "a")
    assert len(session.memory) == cfg.memory.max_turns


def test_a_session_needs_a_positive_question_limit():
    svc = AnswerService(None, None, MockLLM())  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ChatSession(svc, MockLLM(), ConversationMemory(6, 500), "s", 0)