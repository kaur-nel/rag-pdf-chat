"""Headless tests of the Streamlit script with Streamlit's AppTest.

They use a fake embedder and a scripted language model, so no model is downloaded and no request
is sent. They check behaviour and wiring, not how the page looks.
"""
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from rag import webapp
from rag.config import ConfigError, load_config
from rag.llm.base import LLMProvider, LLMQuotaExhaustedError
from rag.rewrite import REWRITE_SYSTEM_PROMPT

from .helpers import new_store
from .test_webapp import LONG_A, LONG_B, make_service, pdf

SCRIPT = str(Path(__file__).resolve().parents[1] / "src" / "rag" / "ui_app.py")
ANSWER = "Apples grow in orchards [1]."
REWRITTEN = "Where do pears and oranges grow?"


class ScriptedLLM(LLMProvider):
    """Answers every question with `answer`; rewrites follow-ups to REWRITTEN."""

    name = "mock"

    def __init__(self, answer=ANSWER, stream_error=None):
        self.answer = answer
        self.stream_error = stream_error
        self.calls = []

    def generate(self, prompt, system=None):
        self.calls.append(system)
        if system == REWRITE_SYSTEM_PROMPT:
            return REWRITTEN
        return self.answer

    def stream(self, prompt, system=None):
        self.calls.append(system)
        if self.stream_error is not None:
            yield "Apples grow "
            raise self.stream_error
        for word in self.answer.split(" "):
            yield word + " "


@pytest.fixture
def env(monkeypatch):
    """Shared fake resources, as the real app shares them between browser sessions."""
    st.cache_resource.clear()
    cfg = load_config()
    cfg.llm.provider = "mock"
    store = new_store()
    documents, _ = make_service(store)
    llm = ScriptedLLM()
    res = webapp.Resources(cfg, store, llm, documents)
    monkeypatch.setattr(webapp, "build_resources", lambda cfg=None: res)
    yield res
    st.cache_resource.clear()


def start() -> AppTest:
    return AppTest.from_file(SCRIPT, default_timeout=30).run()


def texts(at: AppTest) -> list[str]:
    return [t.value for t in at.text] + [t.value for t in at.sidebar.text]


def upload(at: AppTest, tmp_path, name: str, body: str, data: bytes | None = None) -> AppTest:
    # reportlab stamps each PDF with the time, so identical bytes must be built once and reused
    data = data or pdf(tmp_path, f"src{abs(hash(name + body))}.pdf", body)
    at.sidebar.file_uploader[0].upload(name, data, "application/pdf")
    return at.run()


def ask(at: AppTest, question: str) -> AppTest:
    at.chat_input[0].set_value(question)
    return at.run()


def button(at: AppTest, label: str):
    return next(b for b in at.sidebar.button if b.label == label)


def test_a_new_session_has_no_documents_and_a_disabled_chat_box(env):
    at = start()
    assert not at.exception
    assert at.chat_input[0].disabled
    assert any("Upload a PDF" in i.value for i in at.info)
    assert "Documents 0/5 · Chunks 0/1500" in texts(at)
    assert any("English documents" in c.value for c in at.sidebar.caption)


def test_uploading_a_pdf_enables_the_chat_and_lists_it(env, tmp_path):
    at = upload(start(), tmp_path, "fruit.pdf", LONG_A)
    assert not at.exception
    assert not at.chat_input[0].disabled
    shown = texts(at)
    assert any(t.startswith("Done: Indexed fruit.pdf") for t in shown)
    assert "fruit.pdf (1 chunks)" in shown
    assert "Documents 1/5 · Chunks 1/1500" in shown
    assert not at.sidebar.file_uploader[0].value  # emptied, so the same file can come again


def test_a_bad_file_shows_an_error_line_and_no_traceback(env, tmp_path):
    at = start()
    at.sidebar.file_uploader[0].upload("x.pdf", b"not a pdf at all", "application/pdf")
    at.run()
    assert not at.exception
    assert any(t.startswith("Error: x.pdf") for t in texts(at))
    assert at.chat_input[0].disabled


def test_the_same_file_twice_is_noted_not_added(env, tmp_path):
    data = pdf(tmp_path, "once.pdf", LONG_A)
    at = upload(start(), tmp_path, "fruit.pdf", LONG_A, data)
    at = upload(at, tmp_path, "fruit.pdf", LONG_A, data)
    assert any("already in this session" in t for t in texts(at))
    assert "Documents 1/5 · Chunks 1/1500" in texts(at)


def test_the_document_limit_is_enforced_in_the_app(env, tmp_path):
    env.documents._limits = env.documents._limits.model_copy(update={"max_docs_per_session": 1})
    at = upload(start(), tmp_path, "a.pdf", LONG_A)
    at = upload(at, tmp_path, "b.pdf", LONG_B)
    assert any(t.startswith("Error: b.pdf") and "limit" in t for t in texts(at))
    assert "b.pdf (1 chunks)" not in texts(at)


def test_a_file_with_an_email_asks_before_indexing(env, tmp_path):
    body = "Write to jane.doe@example.com about the apples growing near the old river."
    at = upload(start(), tmp_path, "pii.pdf", body)
    assert not at.exception
    assert any("Index pii.pdf anyway?" in t for t in texts(at))
    assert any(t.startswith("Warning:") for t in texts(at))
    assert at.chat_input[0].disabled
    button(at, "Index anyway").click()
    at.run()
    assert not at.exception
    assert "pii.pdf (1 chunks)" in texts(at)
    assert not at.chat_input[0].disabled


def test_skipping_a_file_with_personal_data_indexes_nothing(env, tmp_path):
    body = "Write to jane.doe@example.com about the apples growing near the old river."
    at = upload(start(), tmp_path, "pii.pdf", body)
    button(at, "Skip").click()
    at.run()
    assert "Note: Skipped pii.pdf." in texts(at)
    assert at.chat_input[0].disabled
    assert env.store.list_documents(at.session_state.session_id) == []


def test_a_question_gets_a_cited_answer_with_sources(env, tmp_path):
    at = upload(start(), tmp_path, "fruit.pdf", LONG_A)
    at = ask(at, "Where do apples grow?")
    assert not at.exception
    shown = texts(at)
    assert "Where do apples grow?" in shown
    assert ANSWER in shown
    assert "[1] fruit.pdf, page 1" in shown
    assert at.expander[0].label == "Sources (1)"
    assert not any(t.startswith("Searched for") for t in shown)  # no rewrite on the first turn


def test_a_follow_up_shows_what_was_actually_searched_for(env, tmp_path):
    at = upload(start(), tmp_path, "fruit.pdf", LONG_A)
    at = ask(at, "Where do apples grow?")
    at = ask(at, "And pears?")
    assert f"Searched for: {REWRITTEN}" in texts(at)


def test_an_uncited_answer_carries_a_warning(env, tmp_path):
    env.llm.answer = "Apples grow everywhere."
    at = upload(start(), tmp_path, "fruit.pdf", LONG_A)
    at = ask(at, "Where do apples grow?")
    assert any("does not cite" in c.value for c in at.caption)


def test_a_broken_stream_keeps_the_text_and_says_it_was_cut_off(env, tmp_path):
    env.llm.stream_error = webapp.LLMTransientError("connection reset: key=SECRET")
    at = upload(start(), tmp_path, "fruit.pdf", LONG_A)
    at = ask(at, "Where do apples grow?")
    assert not at.exception
    assert any("cut off" in c.value for c in at.caption)
    assert not any("SECRET" in t for t in texts(at))
    assert len(at.session_state.chat.memory) == 0


def test_the_daily_quota_message_is_friendly_and_leaks_nothing(env, tmp_path):
    env.llm.stream_error = None
    at = upload(start(), tmp_path, "fruit.pdf", LONG_A)

    def boom(prompt, system=None):
        raise LLMQuotaExhaustedError("429 RESOURCE_EXHAUSTED key=SECRET")
        yield  # pragma: no cover

    env.llm.stream = boom
    at = ask(at, "Where do apples grow?")
    assert not at.exception
    shown = " ".join(texts(at))
    assert "midnight Pacific" in shown
    assert "SECRET" not in shown


def test_markdown_and_html_from_files_and_models_stay_plain_text(env, tmp_path):
    env.llm.answer = "Apples grow here ![x](https://evil.example/?q=1) <b>bold</b> [1]."
    at = upload(start(), tmp_path, "![x](evil.example).pdf", LONG_A)
    at = ask(at, "Where do apples grow?")
    assert not at.exception
    assert not at.markdown  # nothing the page shows goes through a markdown widget
    assert any("![x](https://evil.example/?q=1)" in t for t in texts(at))


def test_deleting_a_document_clears_the_memory_and_says_so(env, tmp_path):
    at = upload(start(), tmp_path, "fruit.pdf", LONG_A)
    at = ask(at, "Where do apples grow?")
    assert len(at.session_state.chat.memory) == 1
    next(b for b in at.sidebar.button if b.label == "Delete").click()
    at.run()
    assert not at.exception
    assert len(at.session_state.chat.memory) == 0
    assert at.chat_input[0].disabled
    assert any("Removed fruit.pdf" in t for t in texts(at))


def test_new_chat_clears_the_conversation_but_keeps_the_documents(env, tmp_path):
    at = upload(start(), tmp_path, "fruit.pdf", LONG_A)
    at = ask(at, "Where do apples grow?")
    button(at, "New chat").click()
    at.run()
    assert at.session_state.messages == []
    assert len(at.session_state.chat.memory) == 0
    assert "fruit.pdf (1 chunks)" in texts(at)


def test_the_question_box_has_the_configured_length_limit(env):
    at = start()
    assert at.chat_input[0].proto.max_chars == env.cfg.limits.max_question_chars


def test_two_browser_sessions_do_not_see_each_others_documents(env, tmp_path):
    first = upload(start(), tmp_path, "fruit.pdf", LONG_A)
    second = start()
    assert first.session_state.session_id != second.session_state.session_id
    assert second.chat_input[0].disabled
    assert "fruit.pdf (1 chunks)" not in texts(second)
    second = upload(second, tmp_path, "pears.pdf", LONG_B)
    assert "fruit.pdf (1 chunks)" not in texts(second)
    assert "fruit.pdf (1 chunks)" in texts(first.run())


def test_a_startup_error_shows_one_message_and_stops(monkeypatch):
    st.cache_resource.clear()

    def fail(cfg=None):
        raise ConfigError("GEMINI_API_KEY is not set. Add it to your .env file.")

    monkeypatch.setattr(webapp, "build_resources", fail)
    at = start()
    assert [e.value for e in at.error] == ["GEMINI_API_KEY is not set. Add it to your .env file."]
    assert not at.chat_input
    st.cache_resource.clear()

def test_questions_stop_at_the_session_limit_even_after_new_chat(env, tmp_path):
    env.cfg.limits.max_questions_per_session = 1
    at = upload(start(), tmp_path, "fruit.pdf", LONG_A)
    at = ask(at, "Where do apples grow?")
    assert at.chat_input[0].disabled
    button(at, "New chat").click()
    at.run()
    assert at.chat_input[0].disabled
    assert any("allows 1 questions" in i.value for i in at.info)
