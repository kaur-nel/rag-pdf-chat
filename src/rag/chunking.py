"""Split parsed documents into overlapping chunks that never cross a page boundary."""
from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass

from rag.config import ChunkingConfig
from rag.ingest.pdf import ParsedDocument
from rag.tokens import TokenCounter

logger = logging.getLogger(__name__)

MIN_CHUNK_CHARS = 20
_PARAGRAPH = re.compile(r"\n\s*\n")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class Chunk:
    chunk_id: str  # f"{doc_id}:{chunk_index}", stable for identical file content
    doc_id: str
    filename: str
    page_number: int  # 1-based
    chunk_index: int  # 0-based position within the document
    text: str
    token_count: int


def _units(page_text: str) -> list[str]:
    """Split a page into sentence-sized units, flattening line wraps inside paragraphs."""
    units: list[str] = []
    for paragraph in _PARAGRAPH.split(page_text):
        flat = " ".join(paragraph.split())
        if flat:
            units.extend(part for part in _SENTENCE_END.split(flat) if part)
    return units


def _hard_split(text: str, count_tokens: TokenCounter, limit: int) -> list[str]:
    """Last resort for a single huge 'word': cut it by characters until each part fits."""
    tokens = count_tokens(text)
    if tokens <= limit or len(text) <= 1:
        return [text]
    size = max(1, math.ceil(len(text) / math.ceil(tokens / limit)))
    parts = [text[i : i + size] for i in range(0, len(text), size)]
    return [piece for part in parts for piece in _hard_split(part, count_tokens, limit)]


def _split_oversized(text: str, count_tokens: TokenCounter, limit: int) -> list[str]:
    """Split a unit that is longer than a whole chunk, first by words, then by characters."""
    pieces: list[str] = []
    current: list[str] = []
    for word in text.split():
        candidate = " ".join([*current, word])
        if current and count_tokens(candidate) > limit:
            pieces.append(" ".join(current))
            current = [word]
        else:
            current.append(word)
    if current:
        pieces.append(" ".join(current))
    return [part for piece in pieces for part in _hard_split(piece, count_tokens, limit)]


def _sized_units(text: str, count_tokens: TokenCounter, limit: int) -> list[tuple[str, int]]:
    sized: list[tuple[str, int]] = []
    for unit in _units(text):
        tokens = count_tokens(unit)
        if tokens <= limit:
            sized.append((unit, tokens))
        else:
            sized.extend((p, count_tokens(p)) for p in _split_oversized(unit, count_tokens, limit))
    return sized


def _carry_overlap(
    current: list[tuple[str, int]], overlap: int
) -> tuple[list[tuple[str, int]], int]:
    """Take whole trailing units, up to `overlap` tokens, to start the next chunk."""
    carried: list[tuple[str, int]] = []
    total = 0
    for unit, tokens in reversed(current):
        if total + tokens > overlap:
            break
        carried.append((unit, tokens))
        total += tokens
    carried.reverse()
    return carried, total


def chunk_page_text(text: str, cfg: ChunkingConfig, count_tokens: TokenCounter) -> list[str]:
    """Greedily pack sentence units into chunks of at most cfg.chunk_tokens tokens."""
    sized = _sized_units(text, count_tokens, cfg.chunk_tokens)
    chunks: list[str] = []
    current: list[tuple[str, int]] = []
    total = 0
    for unit, tokens in sized:
        if current and total + tokens > cfg.chunk_tokens:
            chunks.append(" ".join(u for u, _ in current))
            current, total = _carry_overlap(current, cfg.overlap_tokens)
            if total + tokens > cfg.chunk_tokens:
                current, total = [], 0  # overlap would not leave room for the next unit
        current.append((unit, tokens))
        total += tokens
    if current:
        chunks.append(" ".join(u for u, _ in current))
    return chunks


def chunk_document(
    doc: ParsedDocument, cfg: ChunkingConfig, count_tokens: TokenCounter
) -> list[Chunk]:
    chunks: list[Chunk] = []
    dropped = 0
    for page in doc.pages:
        for text in chunk_page_text(page.text, cfg, count_tokens):
            if len(text) < MIN_CHUNK_CHARS:
                dropped += 1
                continue
            index = len(chunks)
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}:{index}",
                    doc_id=doc.doc_id,
                    filename=doc.filename,
                    page_number=page.page_number,
                    chunk_index=index,
                    text=text,
                    token_count=count_tokens(text),
                )
            )
    logger.info(
        "Chunked '%s': %d chunks, %d tiny fragments dropped",
        doc.filename, len(chunks), dropped,
    )        
    return chunks