"""Spot possible personal data in extracted PDF text, so the user can be warned before indexing.

Pattern matching only: it finds things that look like email addresses, phone numbers, payment
card numbers (Luhn-checked) and US Social Security numbers. It misses plenty (names, addresses,
other countries' ID formats) and it has false positives, so every message calls the matches
"possible". Findings keep counts and page numbers, never the matched text, so nothing sensitive
ends up in logs or in the UI by accident.
"""
from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

from rag.ingest.pdf import PageText

Kind = Literal["card", "ssn", "email", "phone"]

# Detection order: when two patterns match the same characters, the earlier kind wins
# (a card number is not also reported as a phone number).
KINDS: tuple[Kind, ...] = ("card", "ssn", "email", "phone")

_LABELS: dict[Kind, tuple[str, str]] = {
    "email": ("email address", "email addresses"),
    "phone": ("phone number", "phone numbers"),
    "card": ("payment card number", "payment card numbers"),
    "ssn": ("number in US Social Security format", "numbers in US Social Security format"),
}

_CARD_PATTERNS = (
    re.compile(r"(?<![\d-])\d{13,19}(?![\d-])"),
    re.compile(r"(?<![\d-])\d{4}(?:[ -]\d{4}){3}(?![\d-])"),
    re.compile(r"(?<![\d-])\d{4}[ -]\d{6}[ -]\d{5}(?![\d-])"),
)
_SSN = re.compile(r"(?<![\d-])(\d{3})-(\d{2})-(\d{4})(?![\d-])")
_EMAIL = re.compile(
    r"(?<![\w.+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}"
)
_PHONE_INTERNATIONAL = re.compile(r"(?<![\w+])\+\d{1,3}(?:[ .-]?\(?\d{1,5}\)?){2,5}(?!\w)")
_PHONE_US = re.compile(r"(?<![\w-])(?:\(\d{3}\)\s?|\d{3}[ .-])\d{3}[ .-]\d{4}(?![\w-])")

_MAX_PAGES_LISTED = 8


@dataclass(frozen=True)
class Hit:
    kind: Kind
    start: int
    end: int


@dataclass(frozen=True)
class PiiFinding:
    kind: Kind
    count: int
    pages: tuple[int, ...]  # 1-based, ascending


def luhn_ok(digits: str) -> bool:
    total = 0
    for index, char in enumerate(reversed(digits)):
        value = int(char)
        if index % 2 == 1:
            value *= 2
            if value > 9:
                value -= 9
        total += value
    return total % 10 == 0


def _valid_ssn(match: re.Match[str]) -> bool:
    area, group, serial = match.group(1), match.group(2), match.group(3)
    if area in {"000", "666"} or area >= "900":
        return False
    return group != "00" and serial != "0000"


def _digits(text: str) -> str:
    return re.sub(r"\D", "", text)


def find_matches(text: str) -> list[Hit]:
    """Every possible match in the text, by position. The caller slices the text if it needs it."""
    hits: list[Hit] = []

    def free(start: int, end: int) -> bool:
        return all(end <= h.start or start >= h.end for h in hits)

    for pattern in _CARD_PATTERNS:
        for m in pattern.finditer(text):
            digits = _digits(m.group())
            plausible = 13 <= len(digits) <= 19 and len(set(digits)) > 1  # all zeros pass Luhn
            if plausible and luhn_ok(digits) and free(m.start(), m.end()):
                hits.append(Hit("card", m.start(), m.end()))
    for m in _SSN.finditer(text):
        if _valid_ssn(m) and free(m.start(), m.end()):
            hits.append(Hit("ssn", m.start(), m.end()))
    for m in _EMAIL.finditer(text):
        if free(m.start(), m.end()):
            hits.append(Hit("email", m.start(), m.end()))
    for pattern in (_PHONE_INTERNATIONAL, _PHONE_US):
        for m in pattern.finditer(text):
            if 8 <= len(_digits(m.group())) <= 15 and free(m.start(), m.end()):
                hits.append(Hit("phone", m.start(), m.end()))
    return sorted(hits, key=lambda h: h.start)


def scan_pages(pages: Iterable[PageText]) -> list[PiiFinding]:
    """Counts and page numbers per kind, in the fixed order of KINDS; kinds with no match are
    left out."""
    counts: dict[Kind, int] = dict.fromkeys(KINDS, 0)
    where: dict[Kind, set[int]] = {kind: set() for kind in KINDS}
    for page in pages:
        for hit in find_matches(page.text):
            counts[hit.kind] += 1
            where[hit.kind].add(page.page_number)
    return [
        PiiFinding(kind, counts[kind], tuple(sorted(where[kind])))
        for kind in KINDS
        if counts[kind]
    ]


def _pages_text(pages: tuple[int, ...]) -> str:
    shown = ", ".join(str(p) for p in pages[:_MAX_PAGES_LISTED])
    extra = len(pages) - _MAX_PAGES_LISTED
    label = "page" if len(pages) == 1 else "pages"
    return f"{label} {shown}" + (f" and {extra} more" if extra > 0 else "")


def describe_findings(findings: list[PiiFinding], notice: str = "") -> str:
    """One warning sentence per document. Never contains a matched value."""
    if not findings:
        return ""
    parts = []
    for f in findings:
        singular, plural = _LABELS[f.kind]
        parts.append(f"{f.count} {singular if f.count == 1 else plural} ({_pages_text(f.pages)})")
    text = (
        "Possible personal data found by pattern matching (it can be wrong in both directions): "
        + "; ".join(parts)
        + "."
    )
    return f"{text} {notice}".strip()