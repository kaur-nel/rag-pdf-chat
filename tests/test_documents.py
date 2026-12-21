import pytest

from rag import documents
from rag.config import load_config
from rag.documents import (
    DocumentService,
    NoChunksError,
    SessionLimitError,
    build_document_service,
)
from rag.ingest.pdf import EmptyFileError, IngestError, NotAPdfError
from rag.store import VectorStore

from .helpers import FakeEmbedder, new_store, sid
from .test_ask import make_pdf


def word_count(text: str) -> int:
    return len(text.split())


def pdf_bytes(tmp_path, name: str, pages: list[str]) -> bytes:
    return make_pdf(tmp_path / name, pages).read_bytes()


def service(store=None, **limits):
    cfg = load_config()
    store = store or new_store()
    limit_cfg = cfg.limits.model_copy(update=limits)
    return DocumentService(store, limit_cfg, cfg.chunking, word_count), store


def fruit(tmp_path, tag: str = "a", pages: int = 1) -> bytes:
    texts = [f"Apples grow in the orchard near the old river {tag} {i}." for i in range(pages)]
    return pdf_bytes(tmp_path, f"fruit_{tag}_{pages}.pdf", texts)


def test_add_indexes_the_document(tmp_path):
    svc, _ = service()
    s = sid()
    result = svc.add(s, fruit(tmp_path), "fruit.pdf")
    assert (result.filename, result.chunks_added, result.already_indexed) == ("fruit.pdf", 1, False)
    assert [(d.doc_id, d.filename, d.num_chunks) for d in svc.list_documents(s)] == [
        (result.doc_id, "fruit.pdf", 1)
    ]


def test_prepare_stores_nothing_and_index_does(tmp_path):
    svc, store = service()
    s = sid()
    prepared = svc.prepare(s, fruit(tmp_path), "fruit.pdf")
    assert len(prepared.chunks) == 1 and not prepared.already_indexed
    assert store.list_documents(s) == []
    svc.index(s, prepared)
    assert len(store.list_documents(s)) == 1


def test_the_same_file_twice_is_skipped_even_at_the_document_limit(tmp_path):
    svc, _ = service(max_docs_per_session=1)
    s = sid()
    data = fruit(tmp_path)
    svc.add(s, data, "fruit.pdf")
    again = svc.add(s, data, "fruit.pdf")
    assert (again.chunks_added, again.already_indexed) == (0, True)
    assert len(svc.list_documents(s)) == 1


def test_a_different_file_with_the_same_name_is_allowed_with_a_warning(tmp_path):
    svc, _ = service()
    s = sid()
    svc.add(s, fruit(tmp_path, "a"), "fruit.pdf")
    second = svc.add(s, fruit(tmp_path, "b"), "fruit.pdf")
    assert second.chunks_added == 1
    assert "fruit.pdf" in second.warnings[0]
    assert len(svc.list_documents(s)) == 2


def test_a_new_name_gives_no_warning(tmp_path):
    svc, _ = service()
    s = sid()
    svc.add(s, fruit(tmp_path, "a"), "one.pdf")
    assert svc.add(s, fruit(tmp_path, "b"), "two.pdf").warnings == ()


def test_the_document_limit_blocks_the_next_new_document(tmp_path):
    svc, _ = service(max_docs_per_session=2)
    s = sid()
    svc.add(s, fruit(tmp_path, "a"), "a.pdf")
    svc.add(s, fruit(tmp_path, "b"), "b.pdf")
    with pytest.raises(SessionLimitError, match="limit is 2"):
        svc.add(s, fruit(tmp_path, "c"), "c.pdf")
    assert len(svc.list_documents(s)) == 2


def test_the_chunk_limit_blocks_a_document_that_would_exceed_it(tmp_path):
    svc, _ = service(max_chunks_per_session=3)
    s = sid()
    svc.add(s, fruit(tmp_path, "a", pages=2), "a.pdf")
    with pytest.raises(SessionLimitError, match="limit is 3"):
        svc.add(s, fruit(tmp_path, "b", pages=2), "b.pdf")
    assert [d.filename for d in svc.list_documents(s)] == ["a.pdf"]


def test_reaching_the_chunk_limit_exactly_is_allowed(tmp_path):
    svc, _ = service(max_chunks_per_session=3)
    s = sid()
    svc.add(s, fruit(tmp_path, "a", pages=2), "a.pdf")
    assert svc.add(s, fruit(tmp_path, "b", pages=1), "b.pdf").chunks_added == 1


def test_limits_are_checked_again_when_indexing(tmp_path):
    svc, _ = service(max_docs_per_session=1)
    s = sid()
    prepared = svc.prepare(s, fruit(tmp_path, "a"), "a.pdf")
    svc.add(s, fruit(tmp_path, "b"), "b.pdf")  # fills the session after prepare
    with pytest.raises(SessionLimitError):
        svc.index(s, prepared)
    assert [d.filename for d in svc.list_documents(s)] == ["b.pdf"]


def test_two_prepared_copies_of_one_file_index_once(tmp_path):
    svc, _ = service()
    s = sid()
    data = fruit(tmp_path)
    first, second = svc.prepare(s, data, "f.pdf"), svc.prepare(s, data, "f.pdf")
    assert svc.index(s, first).chunks_added == 1
    assert svc.index(s, second).already_indexed is True


def test_a_prepared_already_indexed_file_that_was_deleted_must_be_uploaded_again(tmp_path):
    svc, _ = service()
    s = sid()
    data = fruit(tmp_path)
    first = svc.add(s, data, "f.pdf")
    prepared = svc.prepare(s, data, "f.pdf")
    assert prepared.already_indexed
    svc.delete_document(s, first.doc_id)
    with pytest.raises(IngestError, match="no longer"):
        svc.index(s, prepared)


def test_a_prepared_document_cannot_be_indexed_into_another_session(tmp_path):
    svc, _ = service()
    prepared = svc.prepare(sid(), fruit(tmp_path), "f.pdf")
    with pytest.raises(ValueError, match="another session"):
        svc.index(sid(), prepared)


def test_file_problems_surface_as_ingest_errors(tmp_path):
    svc, _ = service()
    with pytest.raises(EmptyFileError):
        svc.add(sid(), b"", "x.pdf")
    with pytest.raises(NotAPdfError):
        svc.add(sid(), b"hello world", "x.pdf")


def test_a_session_limit_error_is_an_ingest_error():
    assert issubclass(SessionLimitError, IngestError)
    assert issubclass(NoChunksError, IngestError)


def test_a_document_with_no_chunks_is_rejected(tmp_path, monkeypatch):
    svc, _ = service()
    monkeypatch.setattr(documents, "chunk_document", lambda *a, **k: [])
    with pytest.raises(NoChunksError):
        svc.add(sid(), fruit(tmp_path), "f.pdf")


class ExplodingEmbedder(FakeEmbedder):
    def embed(self, texts):
        raise RuntimeError("model crashed")


def test_a_failed_embedding_leaves_nothing_behind(tmp_path):
    store = new_store()
    broken = VectorStore(ExplodingEmbedder(), client=store._client)
    svc, _ = service(store=broken)
    s = sid()
    with pytest.raises(RuntimeError):
        svc.add(s, fruit(tmp_path), "f.pdf")
    assert svc.list_documents(s) == []


def test_delete_removes_a_document_and_reports_how_many_chunks(tmp_path):
    svc, _ = service()
    s = sid()
    result = svc.add(s, fruit(tmp_path, pages=2), "f.pdf")
    assert svc.delete_document(s, result.doc_id) == 2
    assert svc.list_documents(s) == []
    assert svc.delete_document(s, result.doc_id) == 0


def test_after_deleting_a_document_the_same_file_can_be_added_again(tmp_path):
    svc, _ = service(max_docs_per_session=1)
    s = sid()
    data = fruit(tmp_path)
    first = svc.add(s, data, "f.pdf")
    svc.delete_document(s, first.doc_id)
    assert svc.add(s, data, "f.pdf").chunks_added == 1


def test_build_document_service_follows_the_config(tmp_path, monkeypatch):
    cfg = load_config()
    cfg.limits.max_docs_per_session = 1
    monkeypatch.setattr(documents, "make_token_counter", lambda name: word_count)
    svc = build_document_service(cfg, new_store())
    s = sid()
    svc.add(s, fruit(tmp_path, "a"), "a.pdf")
    with pytest.raises(SessionLimitError):
        svc.add(s, fruit(tmp_path, "b"), "b.pdf")