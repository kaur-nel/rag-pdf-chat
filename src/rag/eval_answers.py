"""Ask the real pipeline every question of the evaluation set and keep the answers.

python -m rag.eval_answers [--methods hybrid_rerank hybrid] [--max-requests 60] [--only ID ...]

For each retrieval method, each question goes through the real `ChatSession` (rewrite step,
retrieval, grounded prompt, Gemini, citation checks) in a fresh session, so questions cannot
influence each other. A follow-up is asked after the answer its `follow_up_of` question got in
the same run, exactly as a user would, so the rewrite step has real history to work with.
Nothing here judges the answers; `rag.eval_judge` does that from the saved files.

The run is built for a rate-limited, quota-limited API:
  * every result is written to data/eval/runs/answers_<method>.jsonl the moment it is known;
  * a second run skips what is done, so a quota stop or Ctrl+C loses nothing;
  * `--max-requests` stops cleanly before the budget would be exceeded (a retry can overshoot it
    by a few requests); the daily quota stops the run with a clear message;
  * the questions are asked in the same order for every method, one question at a time for all
    methods, so a partial run still compares like with like.

A transient failure (a 503 after all retries) is not saved, so the question is tried again next
time. A permanent one (for example a response blocked by the safety filter) is saved as status
"error", because retrying it would give the same result and it is a real outcome.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from rag.answer import Answer, QuestionError
from rag.chat import build_chat_session
from rag.chunking import chunk_document
from rag.config import PROJECT_ROOT, AppConfig, ConfigError
from rag.eval_results import ResultsFile, ResultsFileError
from rag.eval_retrieval import is_relevant
from rag.eval_set import DEFAULT_RAW, DEFAULT_SET, EvalItem, EvalSetError, load_items
from rag.ingest.pdf import IngestError, ParsedDocument
from rag.llm.base import (
    LLMError,
    LLMPermanentError,
    LLMProvider,
    LLMQuotaExhaustedError,
    LLMTransientError,
)
from rag.rerank import Reranker
from rag.retrieval import METHODS
from rag.store import VectorStore

logger = logging.getLogger(__name__)

DEFAULT_RUNS_DIR = PROJECT_ROOT / "data" / "eval" / "runs"
DEFAULT_METHODS = ("hybrid_rerank", "hybrid")
DEFAULT_MAX_REQUESTS = 60
SESSION = "eval_answers"
_REMEMBERED = frozenset({"answered", "abstained"})  # the statuses ChatSession keeps in memory
_KIND_ORDER = {"standard": 0, "unanswerable": 1, "follow_up": 2}


# ---- order, headers, file names ------------------------------------------------------------

def order_items(items: Sequence[EvalItem]) -> list[EvalItem]:
    """Standard questions, then unanswerable ones, then follow-ups (whose parents come first).
    The order inside each group is the order of the question file."""
    return sorted(items, key=lambda item: _KIND_ORDER[item.kind])  # sorted() is stable


def set_fingerprint(items: Sequence[EvalItem]) -> str:
    """Identifies the question set by content, so results of another version are never mixed in."""
    canonical = json.dumps([asdict(i) for i in items], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def run_header(cfg: AppConfig, method: str, items: Sequence[EvalItem]) -> dict[str, Any]:
    """Everything that changes the answers. A results file with another header is refused."""
    return {
        "kind": "answers",
        "method": method,
        "provider": cfg.llm.provider,
        "model": cfg.llm.model,
        "temperature": cfg.llm.temperature,
        "max_output_tokens": cfg.llm.max_output_tokens,
        "top_k": cfg.retrieval.top_k,
        "candidate_pool": cfg.retrieval.candidate_pool,
        "reranker": cfg.retrieval.reranker_model if method.endswith("_rerank") else "",
        "chunk_tokens": cfg.chunking.chunk_tokens,
        "overlap_tokens": cfg.chunking.overlap_tokens,
        "embedding_model": cfg.embeddings.model_name,
        "question_set": set_fingerprint(items),
    }


def results_path(runs_dir: Path, method: str) -> Path:
    return runs_dir / f"answers_{method}.jsonl"


# ---- one question --------------------------------------------------------------------------

@dataclass
class RunSummary:
    asked: int = 0  # (question, method) pairs answered in this run
    waiting: list[str] = field(default_factory=list)  # "a11/hybrid: waiting for a01"
    transient: list[str] = field(default_factory=list)  # "a05/hybrid"
    stop_reason: str = ""  # "", "budget" or "quota"
    requests: int = 0
    failed_requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    unmeasured: int = 0


def context_rank(answer: Answer, item: EvalItem) -> int | None:
    """1-based place of the first excerpt shown to the model that holds the passage (right
    document, every `must_contain` phrase); None when there is none or the question has none."""
    if not item.answerable:
        return None
    for rank, source in enumerate(answer.sources, start=1):
        if source.filename == item.doc and is_relevant(source.text, item.must_contain):
            return rank
    return None


def answer_record(
    item: EvalItem,
    method: str,
    answer: Answer,
    history_used: bool,
    usage: dict[str, int],
) -> dict[str, Any]:
    return {
        "item_id": item.item_id,
        "kind": item.kind,
        "doc": item.doc,
        "method": method,
        "question": item.question,
        "standalone_question": answer.standalone_question,
        "history_used": history_used,
        "status": answer.status,
        "text": answer.text,
        "cited": [
            {"number": c.number, "filename": c.filename, "page": c.page_number}
            for c in answer.citations
        ],
        "invalid_citations": list(answer.invalid_citations),
        "sources": [
            {"number": s.number, "filename": s.filename, "page": s.page_number, "text": s.text}
            for s in answer.sources
        ],
        # was a chunk with the passage among the excerpts the model saw? None for unanswerable
        "context_hit_rank": context_rank(answer, item),
        "usage": usage,
    }


def error_record(
    item: EvalItem, method: str, message: str, history_used: bool, usage: dict[str, int]
) -> dict[str, Any]:
    return {
        "item_id": item.item_id, "kind": item.kind, "doc": item.doc, "method": method,
        "question": item.question, "standalone_question": "", "history_used": history_used,
        "status": "error", "text": "", "cited": [], "invalid_citations": [], "sources": [],
        "context_hit_rank": None, "usage": usage, "error": message[:300],
    }


def _usage_dict(delta: Any) -> dict[str, int]:
    return {
        "requests": delta.requests, "failed": delta.failed,
        "input_tokens": delta.input_tokens, "output_tokens": delta.output_tokens,
        "unmeasured": delta.unmeasured,
    }


def run_answers(
    items: Sequence[EvalItem],
    store: VectorStore,
    cfg: AppConfig,
    llm: LLMProvider,
    reranker: Reranker | None,
    files: dict[str, ResultsFile],
    max_requests: int,
    progress: Callable[[str], None] = print,
    known: Sequence[EvalItem] | None = None,
) -> RunSummary:
    """Answer every question of `items` that is not done yet, for every method in `files`.

    `known` is the whole question set, used to find the earlier question of a follow-up when
    only some questions are being run.
    """
    if max_requests < 1:
        raise ValueError("max_requests must be at least 1")
    by_id = {i.item_id: i for i in (known if known is not None else items)}
    summary = RunSummary()
    start = llm.usage.snapshot()
    methods = list(files)
    cfg_for = {}
    for method in methods:
        method_cfg = cfg.model_copy(deep=True)
        method_cfg.retrieval.method = method  # type: ignore[assignment]  # checked by argparse
        cfg_for[method] = method_cfg

    ordered = order_items(items)
    total = len(ordered) * len(methods)
    for item in ordered:
        for method in methods:
            results = files[method]
            if item.item_id in results.done():
                continue
            parent = by_id.get(item.follow_up_of) if item.follow_up_of else None
            parent_rec = results.get(parent.item_id) if parent else None
            if parent is not None and parent_rec is None:
                summary.waiting.append(f"{item.item_id}/{method}: waiting for {parent.item_id}")
                continue
            remember = (
                parent_rec is not None
                and parent_rec["status"] in _REMEMBERED
                and bool(parent_rec["text"])
            )
            needed = 2 if remember else 1  # the rewrite call and the answer call
            used = llm.usage.since(start).requests
            if used + needed > max_requests:
                summary.stop_reason = "budget"
                break

            before = llm.usage.snapshot()
            session = build_chat_session(cfg_for[method], store, llm, SESSION, reranker)
            if remember:
                assert parent is not None and parent_rec is not None
                session.memory.add(parent.question, parent_rec["text"])
            try:
                answer = session.ask(item.question)
            except LLMQuotaExhaustedError as exc:
                logger.error("%s", exc)
                summary.stop_reason = "quota"
                break
            except LLMTransientError as exc:
                logger.warning("%s/%s not saved, will be retried next run: %s",
                               item.item_id, method, exc)
                summary.transient.append(f"{item.item_id}/{method}")
                continue
            except (LLMPermanentError, QuestionError) as exc:
                usage = _usage_dict(llm.usage.since(before))
                results.add(error_record(item, method, str(exc), remember, usage))
                summary.asked += 1
                progress(f"[{len(_all_done(files))}/{total}] {item.item_id} {method}: error")
                continue
            usage = _usage_dict(llm.usage.since(before))
            results.add(answer_record(item, method, answer, remember, usage))
            summary.asked += 1
            progress(
                f"[{len(_all_done(files))}/{total}] {item.item_id} {method}: {answer.status}"
            )
        if summary.stop_reason:
            break

    delta = llm.usage.since(start)
    summary.requests = delta.requests
    summary.failed_requests = delta.failed
    summary.input_tokens = delta.input_tokens
    summary.output_tokens = delta.output_tokens
    summary.unmeasured = delta.unmeasured
    return summary


def _all_done(files: dict[str, ResultsFile]) -> list[tuple[str, str]]:
    return [(m, i) for m, f in files.items() for i in f.done()]


def status_lines(files: dict[str, ResultsFile], items: Sequence[EvalItem]) -> list[str]:
    """One line per method: how many questions are done and what statuses they ended in."""
    lines = []
    wanted = {i.item_id for i in items}
    for method, results in files.items():
        records = [r for r in results.records() if r["item_id"] in wanted]
        counts = Counter(r["status"] for r in records)
        detail = ", ".join(f"{n} {status}" for status, n in sorted(counts.items())) or "nothing yet"
        lines.append(f"{method}: {len(records)} of {len(items)} questions done ({detail})")
    return lines


# ---- command line --------------------------------------------------------------------------

def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Answer the evaluation questions with the LLM")
    parser.add_argument("--set", type=Path, default=DEFAULT_SET, dest="set_path")
    parser.add_argument("--raw", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(DEFAULT_METHODS))
    parser.add_argument("--max-requests", type=_positive_int, default=DEFAULT_MAX_REQUESTS,
                        help="stop before more LLM requests than this are used in this run")
    parser.add_argument("--only", nargs="+", metavar="ID", help="only these question ids")
    parser.add_argument("--plan", action="store_true",
                        help="show what a run would do, without loading models or calling the LLM")
    args = parser.parse_args(argv)

    from rag.config import load_config
    from rag.logging_setup import setup_logging

    setup_logging("WARNING")
    methods = list(dict.fromkeys(args.methods))  # no duplicates, order kept
    try:
        cfg = load_config()
        all_items = load_items(args.set_path)
        items = all_items
        if args.only:
            unknown = set(args.only) - {i.item_id for i in all_items}
            if unknown:
                raise ValueError(f"unknown question ids: {sorted(unknown)}")
            items = [i for i in all_items if i.item_id in set(args.only)]
        files = {
            m: ResultsFile(results_path(args.runs_dir, m), run_header(cfg, m, all_items))
            for m in methods
        }
        for line in status_lines(files, items):
            print(line)
        todo = sum(1 for i in items for m in methods if i.item_id not in files[m].done())
        print(f"provider={cfg.llm.provider} model={cfg.llm.model} methods={', '.join(methods)}")
        print(f"{todo} (question, method) pairs to do; at most {args.max_requests} requests "
              f"in this run, paced at {cfg.llm.requests_per_minute} per minute")
        if args.plan or todo == 0:
            return 0
        summary = _run(cfg, args, items, all_items, files)
    except (ConfigError, IngestError, EvalSetError, ResultsFileError, FileNotFoundError,
            ValueError, OSError) as exc:
        logger.error("%s", exc)
        return 1
    except LLMError as exc:  # for example a missing API key surfaces as ConfigError instead
        logger.error("%s", exc)
        return 1

    for line in status_lines(files, items):
        print(line)
    print(
        f"This run: {summary.asked} answered, {summary.requests} requests "
        f"({summary.failed_requests} failed or retried), "
        f"{summary.input_tokens} input / {summary.output_tokens} output tokens"
        + (f", {summary.unmeasured} without a token count" if summary.unmeasured else "")
    )
    for note in summary.waiting:
        print(f"  skipped, {note}")
    for note in summary.transient:
        print(f"  not saved (temporary error, will be retried): {note}")
    if summary.stop_reason == "budget":
        print("Stopped: the request budget of this run is used. Run the same command again.")
    elif summary.stop_reason == "quota":
        print("Stopped: the daily quota is used up. Run the same command after it resets "
              "(midnight Pacific time). Nothing was lost.")
    incomplete = bool(summary.stop_reason or summary.waiting or summary.transient)
    return 2 if incomplete else 0


def _run(
    cfg: AppConfig,
    args: argparse.Namespace,
    items: list[EvalItem],
    all_items: list[EvalItem],
    files: dict[str, ResultsFile],
) -> RunSummary:
    import chromadb
    from chromadb.config import Settings

    from rag.embeddings import SentenceTransformerEmbedder
    from rag.ingest.pdf import parse_pdf_file
    from rag.llm.factory import build_provider
    from rag.retrieval import build_reranker
    from rag.tokens import make_token_counter

    llm = build_provider(cfg)  # fails fast when the API key is missing
    needs_reranker = any(m.endswith("_rerank") for m in files)
    reranker: Reranker | None = None
    if needs_reranker:
        cfg_r = cfg.model_copy(deep=True)
        cfg_r.retrieval.method = "hybrid_rerank"
        reranker = build_reranker(cfg_r)

    docs: list[ParsedDocument] = []
    for name in sorted({i.doc for i in all_items}):
        path = args.raw / name
        if not path.is_file():
            raise FileNotFoundError(f"missing PDF: {path}")
        docs.append(parse_pdf_file(path, cfg.limits))
    count_tokens = make_token_counter(cfg.embeddings.model_name)
    embedder = SentenceTransformerEmbedder(
        cfg.embeddings.model_name, cfg.embeddings.max_seq_length
    )
    store = VectorStore(
        embedder, client=chromadb.EphemeralClient(settings=Settings(anonymized_telemetry=False))
    )
    for doc in docs:
        store.add_chunks(SESSION, chunk_document(doc, cfg.chunking, count_tokens))
    return run_answers(
        items, store, cfg, llm, reranker, files, args.max_requests, known=all_items
    )


if __name__ == "__main__":
    sys.exit(main())
