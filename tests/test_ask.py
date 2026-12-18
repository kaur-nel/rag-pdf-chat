import io

import pytest
from reportlab.pdfgen import canvas

from rag import ask
from rag.config import load_config
from rag.llm.mock import MockLLM

from .helpers import FakeEmbedder


def make_pdf(path, pages):
    buf = io.BytesIO()
    pdf = canvas.Canvas(buf)
    for text in pages:
        pdf.drawString(72, 750, text)
        pdf.showPage()
    pdf.save()
    path.write_bytes(buf.getvalue())
    return path


@pytest.fixture
def wired(monkeypatch, tmp_path):
    """Run ask.main without models, network or the real chroma_db folder."""
    cfg = load_config()
    cfg.paths.vector_store_dir = tmp_path / "chroma"
    llm = MockLLM(["Apples grow in the orchard [1]."] * 5)
    monkeypatch.setattr(ask, "load_config", lambda: cfg)
    monkeypatch.setattr(ask, "SentenceTransformerEmbedder", lambda *a, **k: FakeEmbedder())
    monkeypatch.setattr(ask, "make_token_counter", lambda name: lambda text: len(text.split()))
    monkeypatch.setattr(ask, "build_provider", lambda cfg: llm)
    pdf = make_pdf(tmp_path / "fruit.pdf", ["Apples grow in the orchard near the old river."])
    return pdf, llm


def test_ask_prints_a_checked_answer_with_its_sources(wired, capsys):
    pdf, llm = wired
    assert ask.main([str(pdf), "Where do apples grow?"]) == 0
    out = capsys.readouterr().out
    assert "indexed 1 chunks" in out
    assert "status: answered" in out
    assert "[1] fruit.pdf p.1: Apples grow in the orchard" in out
    assert len(llm.calls) == 1


def test_ask_stream_prints_the_same_summary(wired, capsys):
    pdf, _ = wired
    assert ask.main([str(pdf), "Where do apples grow?", "--stream"]) == 0
    out = capsys.readouterr().out
    assert "status: answered" in out and "[1] fruit.pdf p.1" in out


def test_asking_again_reuses_the_index(wired, capsys):
    pdf, _ = wired
    ask.main([str(pdf), "apples"])
    capsys.readouterr()
    assert ask.main([str(pdf), "apples"]) == 0
    assert "already indexed" in capsys.readouterr().out


def test_empty_question_and_missing_file_return_1_without_calling_the_llm(wired, tmp_path):
    pdf, llm = wired
    assert ask.main([str(pdf), "   "]) == 1
    assert ask.main([str(tmp_path / "missing.pdf"), "apples"]) == 1
    assert llm.calls == []