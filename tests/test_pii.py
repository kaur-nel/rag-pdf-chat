import logging

import pytest

from rag import documents, pii_scan
from rag.config import load_config
from rag.documents import GEMINI_NOTICE, DocumentService, build_document_service
from rag.ingest.pdf import PageText
from rag.pii import describe_findings, find_matches, luhn_ok, scan_pages

from .helpers import new_store, sid
from .test_ask import make_pdf


def kinds(text: str) -> list[str]:
    return [h.kind for h in find_matches(text)]


# ---- detection ----------------------------------------------------------------------------

@pytest.mark.parametrize(
    "text,expected",
    [
        ("write to a.b@example.com today", ["email"]),
        ("user+tag@mail.example.co.uk", ["email"]),
        ("two: x@y.org and z@w.net", ["email", "email"]),
        ("not an address: a@b and @handle and mail@", []),
    ],
)
def test_emails(text, expected):
    assert kinds(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "4111 1111 1111 1111",
        "4111111111111111",
        "4111-1111-1111-1111",
        "3782 822463 10005",
        "card 5500 0000 0000 0004 expires soon",
    ],
)
def test_card_numbers_that_pass_the_luhn_check_are_found(text):
    assert kinds(text) == ["card"]


@pytest.mark.parametrize(
    "text",
    [
        "4111 1111 1111 1112",  # fails Luhn
        "12345678901234567890",  # 20 digits
        "4111 1111 1111",  # too short
        "0000000000000",  # all zeros pass Luhn but are not a card
        "0000 0000 0000 0000",
    ],
)
def test_digit_strings_that_are_not_cards_are_ignored(text):
    assert "card" not in kinds(text)


@pytest.mark.parametrize(
    "text,found",
    [
        ("123-45-6789", True),
        ("000-12-3456", False),
        ("666-12-3456", False),
        ("900-12-3456", False),
        ("123-00-6789", False),
        ("123-45-0000", False),
        ("1123-45-6789", False),
        ("123-45-67890", False),
    ],
)
def test_us_social_security_format(text, found):
    assert (kinds(text) == ["ssn"]) is found


@pytest.mark.parametrize(
    "text",
    ["+91 98765 43210", "(555) 123-4567", "555-123-4567", "555.123.4567", "+44 20 7946 0958",
     "+1 (555) 123-4567"],
)
def test_phone_numbers(text):
    assert kinds(text) == ["phone"]


@pytest.mark.parametrize(
    "text",
    [
        "from 2017-2018 the firm grew",
        "shipped 1.4 million units and employed 212 people",
        "see 123-456 and version 1.2.3.4",
        "+1 23",
        "founded in 1987 in Lisbon",
        "page 12 of 3,500,000",
    ],
)
def test_ordinary_numbers_are_not_phone_numbers(text):
    assert kinds(text) == []


def test_a_card_number_is_not_also_reported_as_a_phone_or_ssn():
    assert kinds("4111 1111 1111 1111") == ["card"]
    assert kinds("123-45-6789") == ["ssn"]


def test_match_positions_point_at_the_matched_text():
    text = "mail me at a.b@example.com or call 555-123-4567."
    sliced = {h.kind: text[h.start : h.end] for h in find_matches(text)}
    assert sliced == {"email": "a.b@example.com", "phone": "555-123-4567"}


def test_luhn_check():
    assert luhn_ok("4111111111111111")
    assert not luhn_ok("4111111111111112")


# ---- scanning pages and the warning text --------------------------------------------------

PAGES = [
    PageText(1, "Contact: a@b.com, c@d.org."),
    PageText(2, "Nothing here."),
    PageText(4, "Again a@b.com"),
    PageText(7, "Card 4111 1111 1111 1111"),
]


def test_findings_have_counts_and_pages_in_a_fixed_order():
    found = scan_pages(PAGES)
    assert [(f.kind, f.count, f.pages) for f in found] == [("card", 1, (7,)), ("email", 3, (1, 4))]


def test_no_text_and_clean_text_give_no_findings():
    assert scan_pages([]) == []
    assert scan_pages([PageText(1, "Plain report text about kettles.")]) == []
    assert describe_findings([]) == ""


def test_the_warning_names_counts_and_pages_but_never_the_values():
    text = describe_findings(scan_pages(PAGES), notice="NOTICE.")
    assert "3 email addresses (pages 1, 4)" in text
    assert "1 payment card number (page 7)" in text
    assert text.endswith("NOTICE.")
    assert "possible" in text.lower()
    for value in ("a@b.com", "c@d.org", "4111"):
        assert value not in text


def test_a_long_page_list_is_shortened():
    many = [PageText(n, "x@y.com") for n in range(1, 13)]
    text = describe_findings(scan_pages(many))
    assert "12 email addresses (pages 1, 2, 3, 4, 5, 6, 7, 8 and 4 more)" in text


# ---- inside DocumentService ---------------------------------------------------------------

def svc(notice: str = ""):
    cfg = load_config()
    return DocumentService(new_store(), cfg.limits, cfg.chunking, lambda t: len(t.split()),
                           llm_notice=notice)


def pdf_with(tmp_path, name: str, pages: list[str]) -> bytes:
    return make_pdf(tmp_path / name, pages).read_bytes()


def test_prepare_attaches_the_pii_warning(tmp_path):
    service = svc("NOTICE.")
    data = pdf_with(tmp_path, "p.pdf", ["Reach the CEO at jane.doe@example.com for details."])
    prepared = service.prepare(sid(), data, "p.pdf")
    assert [(f.kind, f.count, f.pages) for f in prepared.pii] == [("email", 1, (1,))]
    assert len(prepared.warnings) == 1
    assert "1 email address (page 1)" in prepared.warnings[0]
    assert prepared.warnings[0].endswith("NOTICE.")
    assert "jane.doe" not in prepared.warnings[0]


def test_a_clean_document_has_no_pii_warning(tmp_path):
    prepared = svc().prepare(sid(), pdf_with(tmp_path, "c.pdf", ["Kettles and lamps and clocks."]),
                             "c.pdf")
    assert prepared.pii == () and prepared.warnings == ()


def test_the_warning_survives_into_the_index_result(tmp_path):
    service, s = svc(), sid()
    data = pdf_with(tmp_path, "p.pdf", ["Call 555-123-4567 to order kettles."])
    result = service.index(s, service.prepare(s, data, "p.pdf"))
    assert result.chunks_added == 1 and "phone number" in result.warnings[0]


def test_an_already_indexed_file_is_not_scanned_again(tmp_path):
    service, s = svc(), sid()
    data = pdf_with(tmp_path, "p.pdf", ["Mail jane.doe@example.com about kettles."])
    service.add(s, data, "p.pdf")
    again = service.prepare(s, data, "p.pdf")
    assert again.already_indexed and again.pii == () and again.warnings == ()


def test_matched_values_never_reach_the_logs(tmp_path, caplog):
    service = svc()
    data = pdf_with(tmp_path, "p.pdf", ["Mail jane.doe@example.com card 4111 1111 1111 1111."])
    with caplog.at_level(logging.DEBUG):
        service.prepare(sid(), data, "p.pdf")
    assert "email=1" in caplog.text and "card=1" in caplog.text
    assert "jane.doe" not in caplog.text and "4111" not in caplog.text


@pytest.mark.parametrize("provider,expect_notice", [("gemini", True), ("mock", False)])
def test_the_provider_notice_is_added_only_for_gemini(tmp_path, monkeypatch, provider,
                                                      expect_notice):
    cfg = load_config()
    cfg.llm.provider = provider
    monkeypatch.setattr(documents, "make_token_counter", lambda name: lambda t: len(t.split()))
    service = build_document_service(cfg, new_store())
    data = pdf_with(tmp_path, "p.pdf", ["Mail jane.doe@example.com about kettles."])
    warning = service.prepare(sid(), data, "p.pdf").warnings[0]
    assert (GEMINI_NOTICE in warning) is expect_notice


# ---- the command line ---------------------------------------------------------------------

def test_cli_prints_counts_but_not_values_by_default(tmp_path, capsys):
    pdf = make_pdf(tmp_path / "p.pdf", ["Mail jane.doe@example.com about kettles and lamps."])
    assert pii_scan.main([str(pdf)]) == 0
    out = capsys.readouterr().out
    assert "1 email address (page 1)" in out and "jane.doe" not in out


def test_cli_show_prints_each_match(tmp_path, capsys):
    pdf = make_pdf(tmp_path / "p.pdf", ["Mail jane.doe@example.com about kettles and lamps."])
    assert pii_scan.main([str(pdf), "--show"]) == 0
    assert "page 1 email: jane.doe@example.com" in capsys.readouterr().out


def test_cli_reports_a_clean_file_and_bad_input(tmp_path, capsys):
    clean = make_pdf(tmp_path / "c.pdf", ["Kettles, lamps and clocks are made in Porto."])
    assert pii_scan.main([str(clean)]) == 0
    assert "no possible personal data" in capsys.readouterr().out
    assert pii_scan.main([str(tmp_path / "missing.pdf")]) == 1