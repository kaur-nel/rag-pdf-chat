import io

import pytest
from pypdf import PdfReader, PdfWriter
from reportlab.pdfgen import canvas

from rag.config import LimitsConfig
from rag.ingest.pdf import (
    CorruptPdfError,
    EmptyFileError,
    FileTooLargeError,
    NoExtractableTextError,
    NotAPdfError,
    PasswordProtectedError,
    TooManyPagesError,
    clean_text,
    parse_pdf_bytes,
    parse_pdf_file,
)

LIMITS = LimitsConfig(max_file_mb=10, max_pages=200, max_question_chars=1000)
PAGE_1 = "First page content about apples and oranges in the orchard."
PAGE_2 = "Second page talks about bananas, grapes and the harvest season."


def make_text_pdf(pages: list[str]) -> bytes:
    buf = io.BytesIO()
    pdf = canvas.Canvas(buf)
    for text in pages:
        y = 750
        for line in text.split("\n"):
            pdf.drawString(72, y, line)
            y -= 14
        pdf.showPage()
    pdf.save()
    return buf.getvalue()


def make_blank_pdf(num_pages: int) -> bytes:
    writer = PdfWriter()
    for _ in range(num_pages):
        writer.add_blank_page(width=200, height=200)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def make_encrypted_pdf() -> bytes:
    reader = PdfReader(io.BytesIO(make_text_pdf([PAGE_1])))
    writer = PdfWriter()
    for page in reader.pages:
        writer.add_page(page)
    writer.encrypt("secret", algorithm="AES-256")
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def test_extracts_text_with_page_numbers():
    doc = parse_pdf_bytes(make_text_pdf([PAGE_1, PAGE_2]), "fruit.pdf", LIMITS)
    assert doc.num_pages == 2
    assert [p.page_number for p in doc.pages] == [1, 2]
    assert "apples" in doc.pages[0].text
    assert "bananas" in doc.pages[1].text
    assert doc.empty_pages == ()


def test_doc_id_is_stable_and_content_based():
    data = make_text_pdf([PAGE_1, PAGE_2])
    other = make_text_pdf([PAGE_2, PAGE_1])
    same_a = parse_pdf_bytes(data, "a.pdf", LIMITS).doc_id
    same_b = parse_pdf_bytes(data, "b.pdf", LIMITS).doc_id
    different = parse_pdf_bytes(other, "a.pdf", LIMITS).doc_id
    assert same_a == same_b
    assert same_a != different

@pytest.mark.parametrize(
    ("given", "expected"),
        [
        ("../../etc/report.pdf", "report.pdf"),
        ("C:\\temp\\report.pdf", "report.pdf"),
        ("", "document.pdf"),
    ],
)
def test_filename_is_sanitised(given, expected):
    assert parse_pdf_bytes(make_text_pdf([PAGE_1]), given, LIMITS).filename == expected


def test_empty_file_rejected():
    with pytest.raises(EmptyFileError):
        parse_pdf_bytes(b"", "x.pdf", LIMITS)


def test_not_a_pdf_rejected():
    with pytest.raises(NotAPdfError):
        parse_pdf_bytes(b"hello world, definitely not a pdf", "x.pdf", LIMITS)


def test_file_too_large_rejected():
    small = LimitsConfig(max_file_mb=1, max_pages=200, max_question_chars=1000)
    with pytest.raises(FileTooLargeError):
        parse_pdf_bytes(b"%PDF-" + b"0" * (2 * 1024 * 1024), "big.pdf", small)


def test_too_many_pages_rejected():
    few = LimitsConfig(max_file_mb=10, max_pages=2, max_question_chars=1000)
    with pytest.raises(TooManyPagesError):
        parse_pdf_bytes(make_text_pdf([PAGE_1, PAGE_2, PAGE_1]), "long.pdf", few)


def test_password_protected_rejected():
    with pytest.raises(PasswordProtectedError):
        parse_pdf_bytes(make_encrypted_pdf(), "locked.pdf", LIMITS)


def test_scanned_like_pdf_rejected():
    with pytest.raises(NoExtractableTextError, match="OCR"):
        parse_pdf_bytes(make_blank_pdf(2), "scan.pdf", LIMITS)


def test_corrupt_pdf_rejected():
    garbage = b"%PDF-1.4\nthis is not a real pdf structure at all\n%%EOF"
    with pytest.raises(CorruptPdfError):
        parse_pdf_bytes(garbage, "broken.pdf", LIMITS)


def test_blank_page_inside_normal_pdf_is_recorded_not_fatal():
    long_text = PAGE_1 + " " + PAGE_2
    doc = parse_pdf_bytes(make_text_pdf([long_text, ""]), "mixed.pdf", LIMITS)
    assert doc.num_pages == 2
    assert doc.empty_pages == (2,)
    assert len(doc.pages) == 1


def test_parse_pdf_file_reads_from_disk(tmp_path):
    path = tmp_path / "doc.pdf"
    path.write_bytes(make_text_pdf([PAGE_1]))
    assert parse_pdf_file(path, LIMITS).filename == "doc.pdf"


def test_parse_pdf_file_missing_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        parse_pdf_file(tmp_path / "missing.pdf", LIMITS)


def test_clean_text_joins_hyphenated_line_breaks():
    assert clean_text("an exam-\nple of it") == "an example of it"


def test_clean_text_expands_ligatures_and_removes_nulls():
    assert clean_text("the \ufb01nal\x00 result") == "the final result"


def test_clean_text_collapses_whitespace():
    assert clean_text("a   b\t\tc\n\n\n\nd \n e") == "a b c\n\nd\ne"