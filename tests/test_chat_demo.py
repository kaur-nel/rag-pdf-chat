import pytest

from rag import chat_demo
from rag.config import load_config
from rag.llm.base import LLMQuotaExhaustedError, LLMTransientError
from rag.llm.mock import MockLLM

from .helpers import FakeEmbedder
from .test_ask import make_pdf

A1 = "Apples grow in the orchard [1]."
A2 = "The river runs near the orchard [1]."
REWRITTEN = "Where does the river run in relation to the orchard?"


def scripted(lines):
    """A stand-in for input(): hands out the lines, then behaves like Ctrl+D."""
    items = list(lines)

    def read(_prompt: str) -> str:
        if not items:
            raise EOFError
        return items.pop(0)

    return read


@pytest.fixture
def wired(monkeypatch, tmp_path):
    """Run chat_demo.main without models, network or the real chroma_db folder."""
    cfg = load_config()
    cfg.paths.vector_store_dir = tmp_path / "chroma"

    def install(responses):
        llm = MockLLM(responses)
        monkeypatch.setattr(chat_demo, "build_provider", lambda cfg: llm)
        return llm

    monkeypatch.setattr(chat_demo, "load_config", lambda: cfg)
    monkeypatch.setattr(chat_demo, "SentenceTransformerEmbedder", lambda *a, **k: FakeEmbedder())
    monkeypatch.setattr(
        chat_demo, "make_token_counter", lambda name: lambda text: len(text.split())
    )
    pdf = make_pdf(tmp_path / "fruit.pdf", ["Apples grow in the orchard near the old river."])
    return pdf, install


def test_a_follow_up_is_rewritten_and_shown(wired, capsys):
    pdf, install = wired
    llm = install([A1, REWRITTEN, A2])
    lines = ["Where do apples grow?", "And the river?", "/quit"]
    assert chat_demo.main([str(pdf)], read=scripted(lines)) == 0
    out = capsys.readouterr().out
    assert "indexed 1 chunks" in out
    assert "status: answered" in out and "[1] fruit.pdf p.1" in out
    assert f"searched for: {REWRITTEN}" in out
    assert "remembered turns: 2" in out
    assert len(llm.calls) == 3


def test_clear_forgets_the_conversation(wired, capsys):
    pdf, install = wired
    llm = install([A1, A2])
    lines = ["Where do apples grow?", "/clear", "And the river?", "/quit"]
    assert chat_demo.main([str(pdf)], read=scripted(lines)) == 0
    out = capsys.readouterr().out
    assert "conversation cleared" in out
    assert len(llm.calls) == 2  # no rewrite call after /clear


def test_blank_lines_are_ignored_and_end_of_input_leaves_cleanly(wired):
    pdf, install = wired
    llm = install([])
    assert chat_demo.main([str(pdf)], read=scripted(["", "   "])) == 0
    assert llm.calls == []


def test_ctrl_c_leaves_cleanly(wired):
    pdf, install = wired
    install([])

    def interrupted(_prompt):
        raise KeyboardInterrupt

    assert chat_demo.main([str(pdf)], read=interrupted) == 0


def test_a_too_long_question_is_reported_and_the_chat_goes_on(wired, capsys):
    pdf, install = wired
    llm = install([A1])
    lines = ["apples " * 200, "Where do apples grow?", "/quit"]
    assert chat_demo.main([str(pdf)], read=scripted(lines)) == 0
    out = capsys.readouterr().out
    assert "limit is" in out
    assert len(llm.calls) == 1


def test_a_transient_llm_failure_does_not_end_the_chat(wired, capsys):
    pdf, install = wired
    llm = install([LLMTransientError("busy"), A1])
    lines = ["Where do apples grow?", "Where do apples grow?", "/quit"]
    assert chat_demo.main([str(pdf)], read=scripted(lines)) == 0
    assert "status: answered" in capsys.readouterr().out
    assert len(llm.calls) == 2


def test_an_exhausted_daily_quota_ends_the_chat_with_1(wired):
    pdf, install = wired
    install([LLMQuotaExhaustedError("daily limit")])
    assert chat_demo.main([str(pdf)], read=scripted(["Where do apples grow?", "again"])) == 1


def test_stream_mode_prints_the_same_report(wired, capsys):
    pdf, install = wired
    install([A1])
    lines = ["Where do apples grow?", "/quit"]
    assert chat_demo.main([str(pdf), "--stream"], read=scripted(lines)) == 0
    out = capsys.readouterr().out
    assert "status: answered" in out and "remembered turns: 1" in out


def test_a_missing_file_returns_1_without_calling_the_llm(wired, tmp_path):
    _, install = wired
    llm = install([])
    assert chat_demo.main([str(tmp_path / "missing.pdf")], read=scripted([])) == 1
    assert llm.calls == []