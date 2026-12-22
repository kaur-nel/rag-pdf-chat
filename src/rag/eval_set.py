"""The labelled question set for the RAG evaluation, and a checker for it.

Usage:  python -m rag.eval_set [--set data/eval/rag_eval.json] [--raw data/raw]

Each question names its document and gives `must_contain` phrases that identify the passage that
answers it. A retrieved chunk counts as relevant when it contains all of them (same rule as
`rag.eval_retrieval`). The checker reads the real PDFs through the normal ingestion code and
reports, for every question, the pages where the phrases are found, so no page number is ever
typed by hand. It also warns when a phrase also occurs in another document (a question that two
documents could answer).

Question kinds:
  standard      answerable on its own
  follow_up     elliptical ("And the decoder?"); `follow_up_of` names the earlier question of the
                same document that is asked first; `standalone` is the question written in full
  unanswerable  the documents do not contain the answer; the right behaviour is to abstain
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from rag.config import PROJECT_ROOT

logger = logging.getLogger(__name__)

DEFAULT_SET = PROJECT_ROOT / "data" / "eval" / "rag_eval.json"
DEFAULT_RAW = PROJECT_ROOT / "data" / "raw"
KINDS = ("standard", "follow_up", "unanswerable")
MIN_QUESTIONS = 30


class EvalSetError(ValueError):
    """The question file is malformed. The message says which question and why."""


@dataclass(frozen=True)
class EvalItem:
    item_id: str
    kind: str
    doc: str  # file name in data/raw
    question: str
    reference: str  # short reference answer ("" for unanswerable)
    must_contain: tuple[str, ...]
    follow_up_of: str = ""
    standalone: str = ""

    @property
    def answerable(self) -> bool:
        return self.kind != "unanswerable"


def _text(raw: dict, key: str, item_id: str, required: bool = True) -> str:
    value = raw.get(key, "")
    if not isinstance(value, str) or (required and not value.strip()):
        raise EvalSetError(f"question {item_id}: '{key}' must be a non-empty string")
    return value.strip()


def parse_items(data: object) -> list[EvalItem]:
    """Validate the structure of the question file and return its items."""
    if not isinstance(data, dict) or not isinstance(data.get("questions"), list):
        raise EvalSetError("the file must be an object with a 'questions' list")
    items: list[EvalItem] = []
    seen: dict[str, EvalItem] = {}
    for raw in data["questions"]:
        if not isinstance(raw, dict):
            raise EvalSetError(f"every question must be an object: {raw!r}")
        item_id = raw.get("id")
        if not isinstance(item_id, str) or not item_id.strip() or item_id in seen:
            raise EvalSetError(f"question ids must be unique non-empty strings: {item_id!r}")
        kind = raw.get("kind")
        if kind not in KINDS:
            raise EvalSetError(f"question {item_id}: kind must be one of {', '.join(KINDS)}")
        doc = _text(raw, "doc", item_id)
        question = _text(raw, "question", item_id)
        phrases = raw.get("must_contain", [])
        if not isinstance(phrases, list) or not all(
            isinstance(p, str) and p.strip() for p in phrases
        ):
            raise EvalSetError(f"question {item_id}: must_contain must be a list of phrases")
        follow_up_of = _text(raw, "follow_up_of", item_id, required=False)
        standalone = _text(raw, "standalone", item_id, required=False)
        reference = _text(raw, "reference", item_id, required=False)
        if kind == "unanswerable":
            if phrases or reference or follow_up_of:
                raise EvalSetError(
                    f"question {item_id}: an unanswerable question has no must_contain, "
                    "reference or follow_up_of"
                )
        else:
            if not phrases or not reference:
                raise EvalSetError(f"question {item_id}: needs must_contain and a reference")
        if kind == "follow_up":
            parent = seen.get(follow_up_of)
            if parent is None or parent.kind != "standard" or parent.doc != doc:
                raise EvalSetError(
                    f"question {item_id}: follow_up_of must name an earlier standard question "
                    "of the same document"
                )
            if not standalone:
                raise EvalSetError(f"question {item_id}: a follow-up needs its 'standalone' form")
        elif follow_up_of or standalone:
            raise EvalSetError(f"question {item_id}: only follow-ups use follow_up_of/standalone")
        item = EvalItem(
            item_id, kind, doc, question, reference, tuple(p.strip() for p in phrases),
            follow_up_of, standalone,
        )
        seen[item_id] = item
        items.append(item)
    if len(items) < MIN_QUESTIONS:
        raise EvalSetError(
            f"the set has {len(items)} questions; the spec asks for {MIN_QUESTIONS}+"
        )
    return items


def load_items(path: Path = DEFAULT_SET) -> list[EvalItem]:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise EvalSetError(f"{path} is not valid JSON: {exc}") from exc
    return parse_items(data)


def normalize(text: str) -> str:
    return " ".join(text.lower().split())


@dataclass
class ItemCheck:
    item: EvalItem
    pages: list[int] = field(default_factory=list)  # pages of the right document with all phrases
    in_document: bool = False  # all phrases occur somewhere in the document (maybe across pages)
    also_in: list[str] = field(default_factory=list)  # other documents that contain all phrases

    @property
    def problem(self) -> str:
        if not self.item.answerable:
            return ""
        if not self.in_document:
            return "a phrase is not in the document"
        if not self.pages:
            return "phrases are in the document but never on one page"
        return ""


def check_items(items: list[EvalItem], pages_by_doc: dict[str, list[str]]) -> list[ItemCheck]:
    """Look each answerable question's phrases up in the extracted page texts.

    `pages_by_doc` maps a file name to the text of each page in order (page 1 first).
    """
    normalized = {doc: [normalize(p) for p in pages] for doc, pages in pages_by_doc.items()}
    joined = {doc: " ".join(pages) for doc, pages in normalized.items()}
    results: list[ItemCheck] = []
    for item in items:
        check = ItemCheck(item)
        if item.answerable:
            phrases = [normalize(p) for p in item.must_contain]
            if item.doc not in normalized:
                raise EvalSetError(f"question {item.item_id}: document {item.doc} was not given")
            check.in_document = all(p in joined[item.doc] for p in phrases)
            check.pages = [
                number
                for number, text in enumerate(normalized[item.doc], start=1)
                if all(p in text for p in phrases)
            ]
            check.also_in = sorted(
                doc for doc, text in joined.items()
                if doc != item.doc and all(p in text for p in phrases)
            )
        results.append(check)
    return results


def summarise(items: list[EvalItem]) -> str:
    kinds = Counter(i.kind for i in items)
    docs = Counter(i.doc for i in items)
    parts = ", ".join(f"{kinds[k]} {k}" for k in KINDS)
    where = ", ".join(f"{n} {d}" for d, n in sorted(docs.items()))
    return f"{len(items)} questions ({parts}) over {len(docs)} documents ({where})"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check the RAG evaluation question set")
    parser.add_argument("--set", type=Path, default=DEFAULT_SET, dest="set_path")
    parser.add_argument("--raw", type=Path, default=DEFAULT_RAW, help="folder with the PDFs")
    args = parser.parse_args(argv)

    from rag.config import ConfigError, load_config
    from rag.ingest.pdf import IngestError, parse_pdf_file
    from rag.logging_setup import setup_logging

    setup_logging("WARNING")
    try:
        items = load_items(args.set_path)
        cfg = load_config()
        pages_by_doc: dict[str, list[str]] = {}
        for name in sorted({i.doc for i in items}):
            path = args.raw / name
            if not path.is_file():
                logger.error("missing PDF: %s", path)
                return 1
            doc = parse_pdf_file(path, cfg.limits)
            texts = [""] * doc.num_pages
            for page in doc.pages:
                texts[page.page_number - 1] = page.text
            pages_by_doc[name] = texts
        checks = check_items(items, pages_by_doc)
    except (EvalSetError, ConfigError, IngestError) as exc:
        logger.error("%s", exc)
        return 1

    print(summarise(items))
    print(f"\n{'id':<6}{'kind':<14}{'document':<18}pages")
    failures = 0
    for check in checks:
        item = check.item
        if not item.answerable:
            where = "-"
        elif check.problem:
            where = f"PROBLEM: {check.problem}"
            failures += 1
        else:
            where = ", ".join(str(p) for p in check.pages)
            if check.also_in:
                where += f"   (also in {', '.join(check.also_in)})"
            if len(check.pages) > 3:
                where += "   (loose: many pages)"
        print(f"{item.item_id:<6}{item.kind:<14}{item.doc:<18}{where}")
    print(f"\n{failures} problem(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())