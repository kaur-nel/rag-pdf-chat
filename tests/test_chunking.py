from rag.chunking import Chunk, chunk_document, chunk_page_text
from rag.config import ChunkingConfig
from rag.ingest.pdf import PageText, ParsedDocument


def words(text: str) -> int:
    """Test token counter: one token per whitespace-separated word."""
    return len(text.split())


def chars_div_4(text: str) -> int:
    """Test token counter that makes one long 'word' expensive."""
    return max(1, len(text) // 4)


def sentences(n: int) -> list[str]:
    # each sentence is exactly 8 words
    return [f"Sentence {i} is made of exactly seven words." for i in range(n)]


def test_empty_text_gives_no_chunks():
    assert chunk_page_text("", ChunkingConfig(chunk_tokens=50, overlap_tokens=10), words) == []


def test_every_chunk_respects_the_limit():
    cfg = ChunkingConfig(chunk_tokens=50, overlap_tokens=10)
    chunks = chunk_page_text(" ".join(sentences(60)), cfg, words)
    assert len(chunks) > 1
    assert all(words(c) <= 50 for c in chunks)


def test_overlap_repeats_trailing_sentences():
    cfg = ChunkingConfig(chunk_tokens=40, overlap_tokens=16)
    s = sentences(12)
    chunks = chunk_page_text(" ".join(s), cfg, words)
    assert chunks[0] == " ".join(s[0:5])
    assert chunks[1] == " ".join(s[3:8])


def test_zero_overlap_means_no_repetition():
    cfg = ChunkingConfig(chunk_tokens=40, overlap_tokens=0)
    s = sentences(12)
    chunks = chunk_page_text(" ".join(s), cfg, words)
    assert chunks[0] == " ".join(s[0:5])
    assert chunks[1] == " ".join(s[5:10])


def test_single_line_wraps_are_flattened():
    cfg = ChunkingConfig(chunk_tokens=50, overlap_tokens=10)
    assert chunk_page_text("alpha beta\ngamma delta.", cfg, words) == ["alpha beta gamma delta."]


def test_oversized_sentence_is_split_by_words():
    cfg = ChunkingConfig(chunk_tokens=50, overlap_tokens=10)
    long_sentence = " ".join(f"w{i}" for i in range(120)) + "."
    chunks = chunk_page_text(long_sentence, cfg, words)
    assert len(chunks) >= 3
    assert all(words(c) <= 50 for c in chunks)


def test_single_giant_word_is_hard_split():
    cfg = ChunkingConfig(chunk_tokens=20, overlap_tokens=5)
    giant = "x" * 400  # 100 tokens under chars_div_4
    chunks = chunk_page_text(giant, cfg, chars_div_4)
    assert len(chunks) >= 5
    assert all(chars_div_4(c) <= 20 for c in chunks)
    assert "".join(chunks).count("x") >= 400


def _doc(pages: list[str]) -> ParsedDocument:
    return ParsedDocument(
        doc_id="abc123",
        filename="f.pdf",
        num_pages=len(pages),
        pages=tuple(PageText(page_number=i + 1, text=t) for i, t in enumerate(pages)),
        empty_pages=(),
    )


def test_chunks_never_cross_pages_and_carry_page_numbers():
    cfg = ChunkingConfig(chunk_tokens=40, overlap_tokens=8)
    page1 = " ".join(f"Alpha {i} is a sentence about apples today." for i in range(10))
    page2 = " ".join(f"Beta {i} is a sentence about bananas today." for i in range(10))
    chunks = chunk_document(_doc([page1, page2]), cfg, words)
    assert {c.page_number for c in chunks} == {1, 2}
    assert all("Beta" not in c.text for c in chunks if c.page_number == 1)
    assert all("Alpha" not in c.text for c in chunks if c.page_number == 2)


def test_chunk_ids_are_sequential_unique_and_deterministic():
    cfg = ChunkingConfig(chunk_tokens=40, overlap_tokens=8)
    pages = [" ".join(sentences(20)), " ".join(sentences(20))]
    first = chunk_document(_doc(pages), cfg, words)
    second = chunk_document(_doc(pages), cfg, words)
    assert [c.chunk_id for c in first] == [c.chunk_id for c in second]
    assert len({c.chunk_id for c in first}) == len(first)
    assert [c.chunk_index for c in first] == list(range(len(first)))
    assert first[0].chunk_id == "abc123:0"
    assert isinstance(first[0], Chunk)


def test_tiny_fragments_are_dropped():
    cfg = ChunkingConfig(chunk_tokens=40, overlap_tokens=8)
    chunks = chunk_document(_doc(["12", " ".join(sentences(5))]), cfg, words)
    assert all(c.page_number == 2 for c in chunks)