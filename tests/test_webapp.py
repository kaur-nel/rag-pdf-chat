import threading
import time
import tomllib

import pytest

from rag import webapp
from rag.answer import Answer, Citation, QuestionError, Source
from rag.config import PROJECT_ROOT, ConfigError, load_config
from rag.documents import DocumentService
from rag.ingest.pdf import IngestError
from rag.llm.base import LLMPermanentError, LLMQuotaExhaustedError, LLMTransientError
from rag.store import VectorStore

from .helpers import FakeEmbedder, make_chunks, new_store, sid
from .test_ask import make_pdf

LONG_A = "Apples grow in the orchard near the old river and ripen in the autumn."
LONG_B = "Pears and oranges grow in the warm valley beside the old stone bridge."


def make_service(store=None, **limits):
    cfg = load_config()
    store = store or new_store()
    return DocumentService(
        store, cfg.limits.model_copy(update=limits), cfg.chunking, lambda t: len(t.split())
    ), store


def pdf(tmp_path, name, text):
    return make_pdf(tmp_path / name, [text]).read_bytes()


def answer(**kw):
    base = dict(
        text="Apples grow in orchards [1].", status="answered", citations=(), sources=(),
        invalid_citations=(), partial=False, standalone_question="",
    )
    base.update(kw)
    return Answer(**base)


# ---- sessions -----------------------------------------------------------------------------

def test_list_sessions_returns_ids_without_the_collection_prefix():
    store = new_store()
    a, b = sid(), sid()
    store.add_chunks(a, make_chunks("d1", "a.pdf", ["one two"]))
    store.add_chunks(b, make_chunks("d2", "b.pdf", ["three four"]))
    sessions = store.list_sessions()
    assert a in sessions and b in sessions
    assert not any(s.startswith("session_") for s in sessions)


def test_new_session_ids_are_valid_for_the_store_and_unique():
    store = new_store()
    ids = {webapp.new_session_id() for _ in range(50)}
    assert len(ids) == 50
    for session_id in list(ids)[:3]:
        assert session_id.startswith(webapp.WEB_PREFIX)
        store.add_chunks(session_id, make_chunks("d", "a.pdf", ["x y"]))
        store.delete_session(session_id)


def test_purge_removes_only_web_sessions():
    store = new_store()
    web, other = webapp.new_session_id(), sid()
    store.add_chunks(web, make_chunks("d1", "a.pdf", ["one two"]))
    store.add_chunks(other, make_chunks("d2", "b.pdf", ["three four"]))
    assert webapp.purge_web_sessions(store) >= 1
    sessions = store.list_sessions()
    assert web not in sessions
    assert other in sessions


def test_locked_embedder_runs_one_call_at_a_time():
    state = {"active": 0, "max": 0}

    class Slow:
        def embed(self, texts):
            state["active"] += 1
            state["max"] = max(state["max"], state["active"])
            time.sleep(0.02)
            state["active"] -= 1
            return [[1.0] for _ in texts]

    locked = webapp.LockedEmbedder(Slow())
    threads = [threading.Thread(target=locked.embed, args=(["a"],)) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert state["max"] == 1
    assert locked.embed(["a", "b"]) == [[1.0], [1.0]]


def test_build_resources_purges_old_web_sessions_and_wires_the_parts(monkeypatch, tmp_path):
    cfg = load_config()
    cfg.paths.vector_store_dir = tmp_path / "chroma"
    cfg.llm.provider = "mock"
    monkeypatch.setattr(webapp, "SentenceTransformerEmbedder", lambda *a, **k: FakeEmbedder())
    monkeypatch.setattr(webapp, "build_document_service", lambda cfg, store: "docs")
    first = webapp.build_resources(cfg)
    first.store.add_chunks("web-old", make_chunks("d", "a.pdf", ["x y"]))
    first.store.add_chunks("keep-me", make_chunks("d", "a.pdf", ["x y"]))
    second = webapp.build_resources(cfg)
    assert second.store.list_sessions() == ["keep-me"]
    assert second.documents == "docs"
    assert isinstance(second.store, VectorStore)


def test_build_resources_loads_the_reranker_once_when_the_method_needs_one(monkeypatch, tmp_path):
    created = []
    monkeypatch.setattr(
        "rag.rerank.CrossEncoderReranker", lambda name: created.append(name) or object()
    )
    cfg = load_config()
    cfg.paths.vector_store_dir = tmp_path / "chroma"
    cfg.llm.provider = "mock"
    monkeypatch.setattr(webapp, "SentenceTransformerEmbedder", lambda *a, **k: FakeEmbedder())
    monkeypatch.setattr(webapp, "build_document_service", lambda cfg, store: "docs")
    cfg.retrieval.method = "hybrid_rerank"
    res = webapp.build_resources(cfg)
    assert res.reranker is not None
    assert created == [cfg.retrieval.reranker_model]

    cfg.retrieval.method = "hybrid"
    assert webapp.build_resources(cfg).reranker is None
    assert len(created) == 1


# ---- messages for the user ----------------------------------------------------------------

@pytest.mark.parametrize(
    "exc, expected",
    [
        (QuestionError("Please type a question."), "Please type a question."),
        (IngestError("not a PDF"), "not a PDF"),
        (ConfigError("GEMINI_API_KEY is missing"), "GEMINI_API_KEY is missing"),
    ],
)
def test_friendly_error_passes_through_safe_messages(exc, expected):
    assert webapp.friendly_error(exc) == expected


def test_friendly_error_tells_quota_apart_from_other_permanent_errors():
    quota = webapp.friendly_error(LLMQuotaExhaustedError("429 secret details"))
    other = webapp.friendly_error(LLMPermanentError("400 secret details"))
    assert "midnight Pacific" in quota
    assert "midnight" not in other
    assert "secret" not in quota + other


def test_friendly_error_hides_internal_details():
    assert "busy" in webapp.friendly_error(LLMTransientError("boom 503"))
    text = webapp.friendly_error(RuntimeError("/home/x/secret.py line 3"))
    assert "secret" not in text and "Traceback" not in text


def test_status_note_only_warns_for_unverified_or_broken_answers():
    assert webapp.status_note(answer()) == ""
    assert webapp.status_note(answer(status="abstained")) == ""
    assert "does not cite" in webapp.status_note(answer(status="uncited"))
    assert "does not know" in webapp.status_note(answer(status="ungrounded"))
    assert "cut off" in webapp.status_note(answer(partial=True))
    assert "cut off" in webapp.status_note(answer(), stream_failed=True)


def test_cited_sources_lists_only_cited_excerpts_with_short_snippets():
    sources = (
        Source(1, "d1:0", "d1", "a.pdf", 1, "Apples grow in orchards. " * 40),
        Source(2, "d1:1", "d1", "a.pdf", 2, "Oranges."),
    )
    rows = webapp.cited_sources(
        answer(citations=(Citation(1, "d1:0", "d1", "a.pdf", 1),), sources=sources)
    )
    assert [(r.number, r.filename, r.page) for r in rows] == [(1, "a.pdf", 1)]
    assert len(rows[0].snippet) <= webapp.SNIPPET_CHARS + 3
    assert rows[0].snippet.endswith("...")


def test_message_from_answer_shows_the_rewrite_only_when_it_changed_the_question():
    rewritten = webapp.message_from_answer(
        answer(status="uncited", standalone_question="Where do apples grow?"), "And pears?"
    )
    assert rewritten.role == "assistant"
    assert rewritten.searched_for == "Where do apples grow?"
    assert "does not cite" in rewritten.note
    same = webapp.message_from_answer(
        answer(standalone_question="Where do apples grow?"), " Where do apples grow? "
    )
    assert same.searched_for == ""


# ---- uploads ------------------------------------------------------------------------------

def test_upload_indexes_a_clean_file(tmp_path):
    svc, _ = make_service()
    s = sid()
    out = webapp.handle_upload(svc, s, "fruit.pdf", pdf(tmp_path, "f.pdf", LONG_A))
    assert out.pending is None
    assert [n.kind for n in out.notices] == ["success"]
    assert "fruit.pdf" in out.notices[0].text
    assert len(svc.list_documents(s)) == 1


def test_upload_of_a_bad_file_is_an_error_notice_not_an_exception():
    svc, _ = make_service()
    out = webapp.handle_upload(svc, sid(), "notes.pdf", b"this is not a pdf")
    assert [n.kind for n in out.notices] == ["error"]
    assert "notes.pdf" in out.notices[0].text


def test_the_same_file_twice_is_an_info_notice(tmp_path):
    svc, _ = make_service()
    s = sid()
    data = pdf(tmp_path, "f.pdf", LONG_A)
    webapp.handle_upload(svc, s, "f.pdf", data)
    out = webapp.handle_upload(svc, s, "f.pdf", data)
    assert [n.kind for n in out.notices] == ["info"]
    assert len(svc.list_documents(s)) == 1


def test_a_file_with_personal_data_waits_for_confirmation(tmp_path):
    svc, _ = make_service()
    s = sid()
    data = pdf(tmp_path, "p.pdf", "Contact jane.doe@example.com for the apples.")
    out = webapp.handle_upload(svc, s, "p.pdf", data)
    assert out.pending is not None and out.notices == ()
    assert svc.list_documents(s) == []
    done = webapp.confirm_pending(svc, s, out.pending)
    assert [n.kind for n in done.notices][0] == "success"
    assert len(svc.list_documents(s)) == 1


def test_confirming_after_the_limit_filled_up_is_an_error(tmp_path):
    svc, _ = make_service(max_docs_per_session=1)
    s = sid()
    text = "Mail jane.doe@example.com about apples growing in the old orchard near the river."
    out = webapp.handle_upload(svc, s, "p.pdf", pdf(tmp_path, "p.pdf", text))
    webapp.handle_upload(svc, s, "q.pdf", pdf(tmp_path, "q.pdf", LONG_B))
    done = webapp.confirm_pending(svc, s, out.pending)
    assert [n.kind for n in done.notices] == ["error"]


def test_the_session_limit_is_reported_as_an_error(tmp_path):
    svc, _ = make_service(max_docs_per_session=1)
    s = sid()
    webapp.handle_upload(svc, s, "a.pdf", pdf(tmp_path, "a.pdf", LONG_A))
    out = webapp.handle_upload(svc, s, "b.pdf", pdf(tmp_path, "b.pdf", LONG_B))
    assert [n.kind for n in out.notices] == ["error"]


def test_unexpected_errors_become_a_generic_notice(tmp_path):
    svc, _ = make_service()

    def boom(*a, **k):
        raise RuntimeError("secret internals")

    svc.prepare = boom
    out = webapp.handle_upload(svc, sid(), "a.pdf", b"x")
    assert [n.kind for n in out.notices] == ["error"]
    assert "secret" not in out.notices[0].text


def test_notices_are_bounded():
    many = [webapp.Notice("info", str(i)) for i in range(30)]
    assert len(webapp.trim_notices(many)) == webapp.MAX_NOTICES
    assert webapp.trim_notices(many)[-1].text == "29"


# ---- configuration ------------------------------------------------------------------------

def test_streamlit_upload_cap_matches_the_config_limit():
    toml = tomllib.loads((PROJECT_ROOT / ".streamlit" / "config.toml").read_text("utf-8"))
    assert toml["server"]["maxUploadSize"] == load_config().limits.max_file_mb
    assert toml["browser"]["gatherUsageStats"] is False
