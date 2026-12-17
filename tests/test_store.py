import math
import re
import zlib
from uuid import uuid4

import chromadb
import pytest
from chromadb.config import Settings

from rag.chunking import Chunk
from rag.store import VectorStore


class FakeEmbedder:
    """Deterministic bag-of-words vectors, so tests need no model download."""

    def __init__(self) -> None:
        self.batch_sizes: list[int] = []

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.batch_sizes.append(len(texts))
        out = []
        for text in texts:
            vec = [0.0] * 64
            for word in re.findall(r"[a-z]+", text.lower()):
                vec[zlib.crc32(word.encode()) % 64] += 1.0
            norm = math.sqrt(sum(x * x for x in vec)) or 1.0
            out.append([x / norm for x in vec])
        return out


class FailingSecondBatch(FakeEmbedder):
    def embed(self, texts: list[str]) -> list[list[float]]:
        if self.batch_sizes:
            raise RuntimeError("embedding failed")
        return super().embed(texts)


def make_chunks(doc_id: str, filename: str, texts: list[str]) -> list[Chunk]:
    return [
        Chunk(
            chunk_id=f"{doc_id}:{i}", doc_id=doc_id, filename=filename,
            page_number=i + 1, chunk_index=i, text=text, token_count=len(text.split()),
        )
        for i, text in enumerate(texts)
    ]


FRUIT = ["apples and oranges grow in the orchard", "bananas ripen in warm tropical weather"]
SPACE = ["rockets launch satellites into orbit", "planets circle the sun in space"]


def new_store(embedder=None, batch_size=64):
    client = chromadb.EphemeralClient(settings=Settings(anonymized_telemetry=False))
    return VectorStore(embedder or FakeEmbedder(), client=client, batch_size=batch_size)


def sid() -> str:
    return f"t{uuid4().hex[:12]}"  # unique per test: the in-memory client is shared


def test_search_returns_most_relevant_chunk_with_page_and_score():
    store, s = new_store(), sid()
    store.add_chunks(s, make_chunks("d1", "fruit.pdf", FRUIT))
    store.add_chunks(s, make_chunks("d2", "space.pdf", SPACE))
    hits = store.search(s, "rockets and orbit", top_k=2)
    assert len(hits) == 2
    assert hits[0].filename == "space.pdf"
    assert hits[0].page_number == 1
    assert hits[0].score > hits[1].score
    assert 0.0 <= hits[0].score <= 1.0001


def test_adding_same_document_twice_is_skipped():
    store, s = new_store(), sid()
    assert store.add_chunks(s, make_chunks("d1", "fruit.pdf", FRUIT)) == 2
    assert store.add_chunks(s, make_chunks("d1", "fruit.pdf", FRUIT)) == 0
    assert store.list_documents(s)[0].num_chunks == 2


def test_list_documents_sorted_with_counts():
    store, s = new_store(), sid()
    store.add_chunks(s, make_chunks("d2", "space.pdf", SPACE))
    store.add_chunks(s, make_chunks("d1", "fruit.pdf", FRUIT + ["pears are sweet"]))
    docs = store.list_documents(s)
    assert [(d.filename, d.num_chunks) for d in docs] == [("fruit.pdf", 3), ("space.pdf", 2)]


def test_delete_document_removes_only_that_document():
    store, s = new_store(), sid()
    store.add_chunks(s, make_chunks("d1", "fruit.pdf", FRUIT))
    store.add_chunks(s, make_chunks("d2", "space.pdf", SPACE))
    assert store.delete_document(s, "d1") == 2
    assert [d.filename for d in store.list_documents(s)] == ["space.pdf"]
    assert all(h.filename == "space.pdf" for h in store.search(s, "apples", top_k=5))


def test_sessions_are_isolated():
    store = new_store()
    a, b = sid(), sid()
    store.add_chunks(a, make_chunks("d1", "fruit.pdf", FRUIT))
    assert store.search(b, "apples", top_k=3) == []
    assert store.list_documents(b) == []


def test_search_on_empty_store_returns_nothing():
    assert new_store().search(sid(), "anything", top_k=3) == []


def test_bad_inputs_rejected():
    store, s = new_store(), sid()
    store.add_chunks(s, make_chunks("d1", "fruit.pdf", FRUIT))
    with pytest.raises(ValueError):
        store.search(s, "   ", top_k=3)
    with pytest.raises(ValueError):
        store.search(s, "apples", top_k=0)


@pytest.mark.parametrize("bad", ["", "bad id!", "../x", "a" * 51])
def test_unsafe_session_ids_rejected(bad):
    with pytest.raises(ValueError):
        new_store().list_documents(bad)


def test_delete_session_clears_documents():
    store, s = new_store(), sid()
    store.add_chunks(s, make_chunks("d1", "fruit.pdf", FRUIT))
    store.delete_session(s)
    assert store.list_documents(s) == []
    store.delete_session(s)  # deleting a missing session is not an error


def test_mixed_documents_rejected_and_empty_is_noop():
    store, s = new_store(), sid()
    mixed = make_chunks("d1", "a.pdf", FRUIT[:1]) + make_chunks("d2", "b.pdf", SPACE[:1])
    with pytest.raises(ValueError):
        store.add_chunks(s, mixed)
    assert store.add_chunks(s, []) == 0


def test_embedding_is_batched():
    embedder = FakeEmbedder()
    store, s = new_store(embedder, batch_size=2), sid()
    store.add_chunks(s, make_chunks("d1", "x.pdf", [f"word{i} text here" for i in range(5)]))
    assert embedder.batch_sizes == [2, 2, 1]


def test_failure_midway_leaves_no_partial_document():
    store, s = new_store(FailingSecondBatch(), batch_size=2), sid()
    chunks = make_chunks("d1", "x.pdf", [f"word{i} text here" for i in range(5)])
    with pytest.raises(RuntimeError):
        store.add_chunks(s, chunks)
    assert store.list_documents(s) == []