"""Whole-document requests ("summarize this document").

They are not about any particular passage, so similarity search serves them badly. They are
answered from the opening chunks of each document instead.
"""
from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from rag.store import RetrievedChunk

_THING = r"(?:documents?|pdfs?|files?|papers?|reports?|resume)"
_WHICH = r"(?:this|that|the|these|my|all|all the|the uploaded)"
_OBJECT = rf"(?:it|(?:{_WHICH} )?{_THING}|this|these)"

# the whole question must match, so "summarize section 3" still goes through normal search
_REQUEST = re.compile(
    r"(?:(?:can|could|would) you )?(?:please )?"
    r"(?:"
    rf"summari[sz]e(?: {_OBJECT})?"
    r"|(?:(?:give|write|provide)(?: me)? )?(?:(?:a|an) )?(?:(?:short|brief|quick) )?"
    rf"(?:summary|overview)(?: of {_OBJECT})?"
    rf"|what(?:'s| is| are) (?:this|these|{_WHICH} {_THING}) (?:all )?about"
    r"|tl;?dr"
    r")(?: for me)?(?: please)?\s*[?.!]*",
    re.IGNORECASE,
)


def is_summary_request(question: str) -> bool:
    return _REQUEST.fullmatch(" ".join(question.split())) is not None


def opening_chunks(chunks: list[RetrievedChunk], limit: int) -> list[RetrievedChunk]:
    """Up to `limit` chunks from the start of the documents, shared evenly between them.

    `chunks` must be in document order, as VectorStore.get_all_chunks returns them.
    """
    documents: dict[str, list[RetrievedChunk]] = {}
    for chunk in chunks:
        documents.setdefault(chunk.doc_id, []).append(chunk)

    taken = dict.fromkeys(documents, 0)
    left = min(limit, len(chunks))
    while left > 0:
        for doc_id, doc_chunks in documents.items():
            if left > 0 and taken[doc_id] < len(doc_chunks):
                taken[doc_id] += 1
                left -= 1
    return [c for doc_id, doc_chunks in documents.items() for c in doc_chunks[: taken[doc_id]]]
