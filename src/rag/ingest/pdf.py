"""PDF ingestion: validate a file, extract text per page, and clean it."""
from __future__ import annotations

import hashlib
import io
import logging
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

from rag.config import LimitsConfig

logger = logging.getLogger(__name__)

# Heuristic: below this average, a PDF is treated as scanned (image-only).
MIN_AVG_CHARS_PER_PAGE = 25


class IngestError(Exception):
    """Base class for problems with an uploaded document. Messages are safe to show users."""


class EmptyFileError(IngestError):
    pass


class FileTooLargeError(IngestError):
    pass


class NotAPdfError(IngestError):
    pass


class CorruptPdfError(IngestError):
    pass


class PasswordProtectedError(IngestError):
    pass


class TooManyPagesError(IngestError):
    pass


class NoExtractableTextError(IngestError):
    pass


@dataclass(frozen=True)
class PageText:
    page_number: int  # 1-based
    text: str


@dataclass(frozen=True)
class ParsedDocument:
    doc_id: str  # first 16 hex chars of the SHA-256 of the file bytes
    filename: str
    num_pages: int
    pages: tuple[PageText, ...]  # only pages that have text
    empty_pages: tuple[int, ...]  # 1-based numbers of pages with no extractable text

    @property
    def total_chars(self) -> int:
        return sum(len(page.text) for page in self.pages)


_HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")
_SPACES = re.compile(r"[ \t]+")
_SPACE_AROUND_NEWLINE = re.compile(r" ?\n ?")
_MANY_NEWLINES = re.compile(r"\n{3,}")


def clean_text(text: str) -> str:
    """Normalise extracted text.

    Known trade-off: a real hyphenated word split across lines ("state-\\nof-the-art")
    is joined without its hyphen, because it cannot be told apart from a soft hyphen.
    """
    text = text.replace("\x00", "")
    text = unicodedata.normalize("NFKC", text)  # also expands ligatures such as "ﬁ"
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _HYPHEN_BREAK.sub(r"\1\2", text)
    text = _SPACES.sub(" ", text)
    text = _SPACE_AROUND_NEWLINE.sub("\n", text)
    text = _MANY_NEWLINES.sub("\n\n", text)
    return text.strip()


def _safe_name(filename: str) -> str:
    """Keep only the last path component, handling both / and \\ separators."""
    name = re.split(r"[\\/]", filename or "")[-1].strip()
    return name or "document.pdf"


def _check_size(name: str, size: int, limits: LimitsConfig) -> None:
    if size > limits.max_file_mb * 1024 * 1024:
        raise FileTooLargeError(f"'{name}' is larger than the {limits.max_file_mb} MB limit.")


def _extract_page(reader: PdfReader, index: int, name: str) -> str:
    try:
        raw = reader.pages[index].extract_text() or ""
    except Exception:  # noqa: BLE001 - untrusted PDFs can make the parser raise many types
        logger.warning("Page %d of '%s' could not be parsed; treating it as empty", index + 1, name)
        return ""
    return clean_text(raw)


def parse_pdf_bytes(data: bytes, filename: str, limits: LimitsConfig) -> ParsedDocument:
    """Validate and parse a PDF held in memory (for example, a Streamlit upload)."""
    name = _safe_name(filename)
    if not data:
        raise EmptyFileError(f"'{name}' is empty.")
    _check_size(name, len(data), limits)
    if b"%PDF-" not in data[:1024]:
        raise NotAPdfError(f"'{name}' is not a PDF file.")

    try:
        reader = PdfReader(io.BytesIO(data))
        unlocked = (not reader.is_encrypted) or bool(reader.decrypt(""))
        num_pages = len(reader.pages) if unlocked else 0
    except Exception as exc:  # noqa: BLE001 - untrusted inputraise CorruptPdfError(f"'{name}' could not be read as a PDF ({type(exc).__name__}).") from exc
        raise CorruptPdfError(
            f"'{name}' could not be read as a PDF ({type(exc).__name__})."
        ) from exc
    if not unlocked:
        raise PasswordProtectedError(f"'{name}' is password-protected. Remove the password first.")
    if num_pages == 0:
        raise CorruptPdfError(f"'{name}' contains no pages.")
    if num_pages > limits.max_pages:
        raise TooManyPagesError(f"'{name}' has {num_pages} pages; the limit is {limits.max_pages}.")

    pages: list[PageText] = []
    empty: list[int] = []
    for index in range(num_pages):
        text = _extract_page(reader, index, name)
        if text:
            pages.append(PageText(page_number=index + 1, text=text))
        else:
            empty.append(index + 1)

    total_chars = sum(len(p.text) for p in pages)
    if total_chars < MIN_AVG_CHARS_PER_PAGE * num_pages:
        raise NoExtractableTextError(
            f"'{name}' has little or no selectable text ({total_chars} characters in "
            f"{num_pages} pages). It looks scanned; OCR is not supported."
        )

    doc = ParsedDocument(
        doc_id=hashlib.sha256(data).hexdigest()[:16],
        filename=name,
        num_pages=num_pages,
        pages=tuple(pages),
        empty_pages=tuple(empty),
    )
    logger.info(
        "Parsed '%s': %d pages, %d chars, %d pages without text",
        name, num_pages, total_chars, len(empty),
    )
    return doc


def parse_pdf_file(path: Path, limits: LimitsConfig) -> ParsedDocument:
    """Parse a PDF on disk, checking its size before reading it into memory."""
    path = Path(path)
    _check_size(path.name, path.stat().st_size, limits)  # FileNotFoundError if missing
    return parse_pdf_bytes(path.read_bytes(), path.name, limits)