"""Retrieval evaluation on the labelled set: methods x chunk sizes x top-k. No LLM calls.

python -m rag.eval_grid [--sizes 128 200 254] [--methods ...] [--no-rerank] [--out-dir docs]

All documents of the question set are indexed into ONE session (as a user who uploads several
files would), once per chunk size. A retrieved chunk is a hit when it comes from the question's
own document AND contains all of its `must_contain` phrases. If a size cuts a phrase in half so
that no chunk of the document holds it, the question is "unreachable" at that size: it is left out
of that size's totals and listed, so a size is not punished for how a label happens to fall.

The report (docs/retrieval_eval.md) and the raw ranks (docs/retrieval_eval.json) are written by
this program; nothing in them is typed by hand.
"""
from __future__ import annotations

import argparse
import json
import logging
import statistics
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

from rag.chunking import Chunk, chunk_document
from rag.config import PROJECT_ROOT, ChunkingConfig, ConfigError
from rag.eval_retrieval import is_relevant
from rag.eval_set import DEFAULT_RAW, DEFAULT_SET, EvalItem, EvalSetError, load_items
from rag.ingest.pdf import IngestError, ParsedDocument
from rag.rerank import Reranker
from rag.retrieval import METHODS, Retriever
from rag.store import RetrievedChunk, VectorStore

logger = logging.getLogger(__name__)

DEFAULT_SIZES = (128, 200, 254)
OVERLAP_FRACTION = 0.2  # overlap = 20% of the chunk size at every size
KS = (1, 3, 5, 8)
DEPTH = max(KS)
DEFAULT_OUT_DIR = PROJECT_ROOT / "docs"
SESSION = "eval_grid"

TokenCounter = Callable[[str], int]


def overlap_for(size: int) -> int:
    return max(1, round(size * OVERLAP_FRACTION))


@dataclass(frozen=True)
class Query:
    key: str  # "a01", or "a11:raw" for the unrewritten form of a follow-up
    item: EvalItem
    text: str
    variant: str  # "standard", "standalone" or "raw"

    @property
    def headline(self) -> bool:
        return self.variant != "raw"


def build_queries(items: Sequence[EvalItem]) -> list[Query]:
    """Every answerable question; each follow-up is searched in its standalone and raw form."""
    queries: list[Query] = []
    for item in items:
        if not item.answerable:
            continue
        if item.kind == "follow_up":
            queries.append(Query(item.item_id, item, item.standalone, "standalone"))
            queries.append(Query(f"{item.item_id}:raw", item, item.question, "raw"))
        else:
            queries.append(Query(item.item_id, item, item.question, "standard"))
    return queries


def is_hit(chunk: RetrievedChunk | Chunk, item: EvalItem) -> bool:
    return chunk.filename == item.doc and is_relevant(chunk.text, item.must_contain)


def first_hit_rank(chunks: Sequence[RetrievedChunk], item: EvalItem) -> int | None:
    for rank, chunk in enumerate(chunks, start=1):
        if is_hit(chunk, item):
            return rank
    return None


def unreachable_items(items: Sequence[EvalItem], chunks: Sequence[Chunk]) -> list[str]:
    """Answerable questions that no chunk of the right document contains in full."""
    return [
        item.item_id for item in items
        if item.answerable and not any(is_hit(c, item) for c in chunks)
    ]


@dataclass
class SizeInfo:
    size: int
    overlap: int
    chunks: int
    chunks_per_doc: dict[str, int]
    unreachable: list[str]


@dataclass
class Cell:
    size: int
    method: str
    ranks: dict[str, int | None]  # query key -> rank of the first hit (None: not in the top DEPTH)
    ms_per_query: float


@dataclass
class GridResult:
    sizes: dict[int, SizeInfo] = field(default_factory=dict)
    cells: list[Cell] = field(default_factory=list)
    skipped_methods: list[str] = field(default_factory=list)
    top1_dense: dict[str, float] = field(default_factory=dict)  # item id -> best cosine
    top1_size: int = 0  # chunk size the top1_dense scores were taken at

    def cell(self, size: int, method: str) -> Cell | None:
        return next((c for c in self.cells if c.size == size and c.method == method), None)


def tally(ranks: dict[str, int | None], keys: Sequence[str]) -> dict[str, Any]:
    """hit counts at each k and the mean reciprocal rank over `keys`."""
    values = [ranks[k] for k in keys]
    out: dict[str, Any] = {"n": len(values)}
    for k in KS:
        out[f"hit@{k}"] = sum(r is not None and r <= k for r in values)
    out["mrr"] = sum(1.0 / r for r in values if r is not None) / len(values) if values else 0.0
    return out


def scored_keys(
    grid: GridResult, queries: Sequence[Query], size: int, headline: bool = True
) -> list[str]:
    """Keys of the queries counted at `size` (reachable ones only)."""
    unreachable = set(grid.sizes[size].unreachable)
    return [
        q.key for q in queries
        if q.item.item_id not in unreachable and q.headline == headline
    ]


def run_grid(
    items: Sequence[EvalItem],
    docs: Sequence[ParsedDocument],
    store_factory: Callable[[], VectorStore],
    count_tokens: TokenCounter,
    sizes: Sequence[int],
    methods: Sequence[str],
    reranker: Reranker | None,
    candidate_pool: int = 20,
    mmr_lambda: float = 0.5,
) -> tuple[GridResult, list[Query]]:
    """Index every document at each size and run every method over every query."""
    wanted = [m for m in methods if m in METHODS]
    if len(wanted) != len(methods):
        raise ValueError(f"unknown method; choose from {', '.join(METHODS)}")
    grid = GridResult()
    runnable = []
    for method in wanted:
        if method.endswith("_rerank") and reranker is None:
            grid.skipped_methods.append(method)
        else:
            runnable.append(method)
    queries = build_queries(items)
    top1_size = sizes[min(range(len(sizes)), key=lambda i: abs(sizes[i] - 200))]
    grid.top1_size = top1_size

    for size in sizes:
        cfg = ChunkingConfig(chunk_tokens=size, overlap_tokens=overlap_for(size))
        chunks: list[Chunk] = []
        by_doc: list[list[Chunk]] = []
        per_doc: dict[str, int] = {}
        for doc in docs:
            doc_chunks = chunk_document(doc, cfg, count_tokens)
            per_doc[doc.filename] = len(doc_chunks)
            by_doc.append(doc_chunks)
            chunks.extend(doc_chunks)
        grid.sizes[size] = SizeInfo(
            size, cfg.overlap_tokens, len(chunks), per_doc, unreachable_items(items, chunks)
        )
        store = store_factory()
        store.delete_session(SESSION)
        for doc_chunks in by_doc:
            store.add_chunks(SESSION, doc_chunks)  # the store takes one document at a time
        retriever = Retriever(store, reranker, candidate_pool, mmr_lambda)
        logger.info("size %d: %d chunks indexed", size, len(chunks))

        if size == top1_size:
            for item in items:
                text = item.standalone or item.question
                hits = store.search(SESSION, text, 1)
                if hits:
                    grid.top1_dense[item.item_id] = hits[0].score

        for method in runnable:
            retriever.retrieve(SESSION, queries[0].text, method, DEPTH)  # warm-up, not timed
            ranks: dict[str, int | None] = {}
            started = time.perf_counter()
            for query in queries:
                found = retriever.retrieve(SESSION, query.text, method, DEPTH)
                ranks[query.key] = first_hit_rank(found, query.item)
            elapsed_ms = (time.perf_counter() - started) / len(queries) * 1000
            grid.cells.append(Cell(size, method, ranks, elapsed_ms))
            logger.info("size %d, %s done", size, method)
        store.delete_session(SESSION)
    return grid, queries


# ---- report -------------------------------------------------------------------------------

def _frac(count: int, n: int) -> str:
    return f"{count}/{n}"


def _row(cells: Sequence[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    return [_row(header), _row(["---"] * len(header)), *(_row(r) for r in rows), ""]


def method_table(grid: GridResult, queries: Sequence[Query]) -> list[str]:
    header = ["method", "size", "scored", *[f"hit@{k}" for k in KS], "MRR", "ms/query"]
    rows = []
    for cell in grid.cells:
        keys = scored_keys(grid, queries, cell.size)
        t = tally(cell.ranks, keys)
        rows.append([
            cell.method, str(cell.size), str(t["n"]),
            *[_frac(t[f"hit@{k}"], t["n"]) for k in KS], f"{t['mrr']:.3f}",
            f"{cell.ms_per_query:.0f}",
        ])
    return _table(header, rows)


def best_cell(grid: GridResult, queries: Sequence[Query], k: int = 5) -> Cell | None:
    """Highest hit rate at k (ties: higher MRR, then the smaller size, then method order)."""
    best, best_key = None, None
    for cell in grid.cells:
        t = tally(cell.ranks, scored_keys(grid, queries, cell.size))
        if not t["n"]:
            continue
        key = (t[f"hit@{k}"] / t["n"], t["mrr"], -cell.size, -METHODS.index(cell.method))
        if best_key is None or key > best_key:
            best, best_key = cell, key
    return best


def per_document_table(
    grid: GridResult, queries: Sequence[Query], cell: Cell, docs: Sequence[str]
) -> list[str]:
    rows = []
    unreachable = set(grid.sizes[cell.size].unreachable)
    for doc in docs:
        keys = [q.key for q in queries if q.headline and q.item.doc == doc
                and q.item.item_id not in unreachable]
        t = tally(cell.ranks, keys)
        rows.append([doc, str(t["n"]), *[_frac(t[f"hit@{k}"], t["n"]) for k in KS],
                     f"{t['mrr']:.3f}"])
    return _table(["document", "scored", *[f"hit@{k}" for k in KS], "MRR"], rows)


def follow_up_table(grid: GridResult, queries: Sequence[Query], size: int) -> list[str]:
    raw = [q.key for q in queries if q.variant == "raw"
           and q.item.item_id not in grid.sizes[size].unreachable]
    standalone = [k.removesuffix(":raw") for k in raw]
    rows = []
    for cell in (c for c in grid.cells if c.size == size):
        a, b = tally(cell.ranks, raw), tally(cell.ranks, standalone)
        rows.append([cell.method, str(a["n"]), _frac(a["hit@5"], a["n"]),
                     _frac(b["hit@5"], b["n"]), f"{a['mrr']:.3f}", f"{b['mrr']:.3f}"])
    return _table(["method", "follow-ups", "hit@5 raw", "hit@5 standalone",
                   "MRR raw", "MRR standalone"], rows)


def misses(grid: GridResult, queries: Sequence[Query], cell: Cell, k: int = 5) -> list[str]:
    unreachable = set(grid.sizes[cell.size].unreachable)
    return [q.key for q in queries
            if q.headline and q.item.item_id not in unreachable
            and (cell.ranks[q.key] is None or cell.ranks[q.key] > k)]


def _spread(values: list[float]) -> str:
    if not values:
        return "-"
    return f"{min(values):.2f} / {statistics.median(values):.2f} / {max(values):.2f}"


def score_table(grid: GridResult, items: Sequence[EvalItem]) -> list[str]:
    rows = []
    for label, wanted in (("answerable", True), ("unanswerable", False)):
        values = [grid.top1_dense[i.item_id] for i in items
                  if i.answerable == wanted and i.item_id in grid.top1_dense]
        rows.append([label, str(len(values)), _spread(values)])
    return _table(["questions", "n", "min / median / max"], rows)


def render_report(
    grid: GridResult,
    queries: Sequence[Query],
    items: Sequence[EvalItem],
    meta: dict[str, str],
) -> str:
    docs = sorted({i.doc for i in items})
    default_size = grid.top1_size
    default_cell = grid.cell(default_size, meta.get("default_method", "hybrid"))
    best = best_cell(grid, queries)
    headline = [q for q in queries if q.headline]
    out = [
        "# Retrieval evaluation",
        "",
        f"Generated {date.today().isoformat()} by `python -m rag.eval_grid`. No LLM was called.",
        "",
        "## Setup",
        "",
        f"- Embedding model: `{meta.get('embedding_model', '?')}` "
        f"(reads at most {meta.get('max_seq_length', '?')} tokens, so chunks cannot be larger)",
        f"- Documents: {', '.join(docs)} (all indexed together in one session)",
        f"- Questions scored: {len(headline)} answerable "
        f"({sum(i.kind == 'standard' for i in items)} standard, "
        f"{sum(i.kind == 'follow_up' for i in items)} follow-ups in their standalone form); "
        f"{sum(not i.answerable for i in items)} unanswerable questions are not scored here",
        "- Hit rule: the chunk is from the right document and contains every `must_contain` "
        "phrase of the question",
        f"- Overlap: {int(OVERLAP_FRACTION * 100)}% of the chunk size; top-k depth {DEPTH}; "
        f"candidate pool {meta.get('candidate_pool', '?')}",
        "",
        "| chunk size | overlap | chunks | unreachable questions |",
        "| --- | --- | --- | --- |",
    ]
    for size, info in sorted(grid.sizes.items()):
        out.append(_row([str(size), str(info.overlap), str(info.chunks),
                         ", ".join(info.unreachable) or "none"]))
    out.append("")
    if grid.skipped_methods:
        out += [f"**Not run:** {', '.join(grid.skipped_methods)} (the reranker model could not "
                "be loaded).", ""]
    out += ["## All methods, chunk sizes and top-k", "",
            "`scored` is the number of questions counted at that size (unreachable ones are "
            "left out). Cells are hits / scored.", ""]
    out += method_table(grid, queries)
    if best is not None:
        t = tally(best.ranks, scored_keys(grid, queries, best.size))
        out += [
            "## Best configuration by hit@5",
            "",
            f"`{best.method}` at chunk size {best.size}: hit@5 {_frac(t['hit@5'], t['n'])}, "
            f"MRR {t['mrr']:.3f}. Differences of one or two questions are within noise at this "
            "sample size.",
            "",
        ]
        out += ["### Per document", ""] + per_document_table(grid, queries, best, docs)
        out += ["### Questions not in the top 5", "",
                ", ".join(misses(grid, queries, best)) or "none", ""]
    if default_cell is not None:
        t = tally(default_cell.ranks, scored_keys(grid, queries, default_cell.size))
        out += [
            "## Current app default",
            "",
            f"`{default_cell.method}` at chunk size {default_cell.size}, top-k 5: "
            f"hit@5 {_frac(t['hit@5'], t['n'])}, MRR {t['mrr']:.3f}.",
            "",
            "Not in the top 5: " + (", ".join(misses(grid, queries, default_cell)) or "none"),
            "",
        ]
    out += ["## Follow-up questions: raw vs rewritten", "",
            f"Chunk size {default_size}. 'raw' is the elliptical text the user types; "
            "'standalone' is the same question written in full, which is what the rewrite step "
            "aims to produce.", ""]
    out += follow_up_table(grid, queries, default_size)
    out += ["## Top-1 dense similarity", "",
            f"Chunk size {grid.top1_size}. If the two groups did not overlap, a similarity "
            "cutoff could help the app abstain; the ranges show whether they do.", ""]
    out += score_table(grid, items)
    return "\n".join(out).rstrip() + "\n"


def grid_json(grid: GridResult, meta: dict[str, str]) -> dict[str, Any]:
    return {
        "meta": meta,
        "sizes": {
            str(s): {"overlap": i.overlap, "chunks": i.chunks,
                     "chunks_per_doc": i.chunks_per_doc, "unreachable": i.unreachable}
            for s, i in grid.sizes.items()
        },
        "skipped_methods": grid.skipped_methods,
        "cells": [
            {"size": c.size, "method": c.method, "ms_per_query": round(c.ms_per_query, 1),
             "ranks": c.ranks}
            for c in grid.cells
        ],
        "top1_dense": grid.top1_dense,
    }


# ---- command line -------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Retrieval evaluation grid (no LLM calls)")
    parser.add_argument("--set", type=Path, default=DEFAULT_SET, dest="set_path")
    parser.add_argument("--raw", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--sizes", type=int, nargs="+", default=list(DEFAULT_SIZES))
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--no-rerank", action="store_true", help="skip the reranker methods")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args(argv)

    import chromadb
    from chromadb.config import Settings

    from rag.config import load_config
    from rag.embeddings import SentenceTransformerEmbedder
    from rag.ingest.pdf import parse_pdf_file
    from rag.logging_setup import setup_logging
    from rag.rerank import CrossEncoderReranker
    from rag.tokens import make_token_counter

    setup_logging()
    try:
        cfg = load_config()
        limit = cfg.embeddings.max_seq_length - 2
        if not args.sizes or any(s < 20 or s > limit for s in args.sizes):
            raise ConfigError(f"chunk sizes must be between 20 and {limit} tokens")
        items = load_items(args.set_path)
        docs = []
        for name in sorted({i.doc for i in items}):
            path = args.raw / name
            if not path.is_file():
                raise FileNotFoundError(f"missing PDF: {path}")
            docs.append(parse_pdf_file(path, cfg.limits))
        count_tokens = make_token_counter(cfg.embeddings.model_name)
        embedder = SentenceTransformerEmbedder(
            cfg.embeddings.model_name, cfg.embeddings.max_seq_length
        )

        def new_store() -> VectorStore:
            client = chromadb.EphemeralClient(settings=Settings(anonymized_telemetry=False))
            return VectorStore(embedder, client=client)

        reranker: Reranker | None = None
        if not args.no_rerank and any(m.endswith("_rerank") for m in args.methods):
            try:
                logger.info("Loading the reranker (a one-time download on the first run)")
                reranker = CrossEncoderReranker(cfg.retrieval.reranker_model)
            except (OSError, ImportError, RuntimeError, ValueError) as exc:
                logger.error("Reranker not available, its methods are skipped: %s", exc)
        grid, queries = run_grid(
            items, docs, new_store, count_tokens, sorted(set(args.sizes)), args.methods,
            reranker, cfg.retrieval.candidate_pool, cfg.retrieval.mmr_lambda,
        )
    except (ConfigError, IngestError, EvalSetError, FileNotFoundError, ValueError) as exc:
        logger.error("%s", exc)
        return 1

    meta = {
        "embedding_model": cfg.embeddings.model_name,
        "max_seq_length": str(cfg.embeddings.max_seq_length),
        "candidate_pool": str(cfg.retrieval.candidate_pool),
        "default_method": cfg.retrieval.method,
        "seed": str(cfg.seed),
    }
    report = render_report(grid, queries, items, meta)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "retrieval_eval.md").write_text(report, encoding="utf-8")
    (args.out_dir / "retrieval_eval.json").write_text(
        json.dumps(grid_json(grid, meta), indent=1), encoding="utf-8"
    )
    print(report)
    print(f"Written to {args.out_dir / 'retrieval_eval.md'} and retrieval_eval.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())