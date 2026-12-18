"""Compare retrieval methods on a small labelled question set.

Usage: python -m rag.eval_retrieval data\\raw\\attention.pdf data\\eval\\attention_dev.json

A retrieved chunk counts as relevant when it contains ALL of a question's `must_contain`
phrases (case-insensitive, whitespace-normalised).
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from rag.retrieval import METHODS, Retriever
from rag.store import RetrievedChunk

logger = logging.getLogger(__name__)

KS = (1, 3, 5)


@dataclass(frozen=True)
class EvalQuestion:
    qid: str
    question: str
    must_contain: tuple[str, ...]


def load_questions(path: Path) -> list[EvalQuestion]:
    """Read and validate the question file (a JSON list of id / question / must_contain)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError("question file must be a non-empty JSON list")
    questions: list[EvalQuestion] = []
    seen: set[str] = set()
    for item in data:
        try:
            qid, text, phrases = item["id"], item["question"], item["must_contain"]
        except (TypeError, KeyError) as exc:
            raise ValueError(f"each entry needs id, question and must_contain: {item!r}") from exc
        if not isinstance(qid, str) or not qid or qid in seen:
            raise ValueError(f"question ids must be unique non-empty strings: {qid!r}")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"question {qid} has no text")
        if (
            not isinstance(phrases, list)
            or not phrases
            or not all(isinstance(p, str) and p.strip() for p in phrases)
        ):
            raise ValueError(f"question {qid} needs a non-empty list of must_contain phrases")
        seen.add(qid)
        questions.append(EvalQuestion(qid, text.strip(), tuple(phrases)))
    return questions


def normalize(text: str) -> str:
    return " ".join(text.lower().split())


def is_relevant(text: str, phrases: tuple[str, ...]) -> bool:
    haystack = normalize(text)
    return all(normalize(p) in haystack for p in phrases)


def first_relevant_rank(chunks: list[RetrievedChunk], phrases: tuple[str, ...]) -> int | None:
    """1-based rank of the first relevant chunk, or None if none was retrieved."""
    for rank, chunk in enumerate(chunks, start=1):
        if is_relevant(chunk.text, phrases):
            return rank
    return None


def summarise(ranks: list[int | None]) -> dict[str, float]:
    """Hits at each k (counts) and mean reciprocal rank over the questions."""
    out: dict[str, float] = {f"hit@{k}": float(sum(r is not None and r <= k for r in ranks))
                             for k in KS}
    out["mrr"] = sum(1.0 / r for r in ranks if r is not None) / len(ranks) if ranks else 0.0
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare retrieval methods")
    parser.add_argument("pdf", type=Path)
    parser.add_argument("questions", type=Path)
    parser.add_argument("--depth", type=int, default=10, help="results retrieved per question")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--session", default="eval_dev")
    args = parser.parse_args(argv)

    # Heavy imports stay inside main so the metric helpers above import instantly.
    from rag.chunking import chunk_document
    from rag.config import ConfigError, load_config
    from rag.embeddings import SentenceTransformerEmbedder
    from rag.ingest.pdf import IngestError, parse_pdf_file
    from rag.logging_setup import setup_logging
    from rag.rerank import CrossEncoderReranker
    from rag.store import VectorStore
    from rag.tokens import make_token_counter

    setup_logging()
    try:
        cfg = load_config()
        questions = load_questions(args.questions)
        doc = parse_pdf_file(args.pdf, cfg.limits)
        counter = make_token_counter(cfg.embeddings.model_name)
        chunks = chunk_document(doc, cfg.chunking, counter)
        embedder = SentenceTransformerEmbedder(
            cfg.embeddings.model_name, cfg.embeddings.max_seq_length
        )
        store = VectorStore(embedder, persist_dir=cfg.paths.vector_store_dir)
        store.delete_session(args.session)  # always evaluate on a fresh index
        store.add_chunks(args.session, chunks)
        corpus = store.get_all_chunks(args.session)

        usable: list[EvalQuestion] = []
        for q in questions:
            matches = sum(is_relevant(c.text, q.must_contain) for c in corpus)
            if matches == 0:
                print(f"EXCLUDED {q.qid}: its must_contain phrases match no chunk; fix the label")
            else:
                usable.append(q)
                if matches > args.depth // 2:
                    print(f"NOTE {q.qid}: label matches {matches} chunks (loose, easy to hit)")
        if not usable:
            logger.error("No usable questions")
            return 1

        reranker = (
            CrossEncoderReranker(cfg.retrieval.reranker_model)
            if any(m.endswith("_rerank") for m in args.methods)
            else None
        )
        retriever = Retriever(
            store, reranker, cfg.retrieval.candidate_pool, cfg.retrieval.mmr_lambda
        )

        print(f"\n{len(usable)} questions, depth {args.depth}, document {doc.filename} "
              f"({len(corpus)} chunks)")
        print(f"{'method':<15}{'hit@1':>7}{'hit@3':>7}{'hit@5':>7}{'MRR':>8}{'ms/query':>10}")
        missed: dict[str, list[str]] = {}
        for method in args.methods:
            retriever.retrieve(args.session, usable[0].question, method, args.depth)  # warm-up
            ranks: list[int | None] = []
            started = time.perf_counter()
            for q in usable:
                found = retriever.retrieve(args.session, q.question, method, args.depth)
                ranks.append(first_relevant_rank(found, q.must_contain))
            per_query_ms = (time.perf_counter() - started) / len(usable) * 1000
            stats = summarise(ranks)
            n = len(usable)
            print(f"{method:<15}{int(stats['hit@1']):>4}/{n:<2}{int(stats['hit@3']):>4}/{n:<2}"
                  f"{int(stats['hit@5']):>4}/{n:<2}{stats['mrr']:>8.3f}{per_query_ms:>10.0f}")
            missed[method] = [q.qid for q, r in zip(usable, ranks, strict=True)
                              if r is None or r > 5]
        print("\nnot in top 5:")
        for method, qids in missed.items():
            print(f"  {method:<15}{', '.join(qids) if qids else '-'}")
        store.delete_session(args.session)
    except (ConfigError, IngestError, FileNotFoundError, ValueError) as exc:
        logger.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())