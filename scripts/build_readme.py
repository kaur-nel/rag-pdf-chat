"""Fill the generated block of README.md from the evaluation reports (`make readme`)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
START, END = "<!-- results:start -->", "<!-- results:end -->"


def _frac(value: dict) -> str:
    return f"{value['n']}/{value['of']}"


def render(evaluation: dict, retrieval: dict, pricing: dict,
           method: str = "bm25") -> str:
    """Return the Markdown results block."""
    if pricing["model"] != evaluation["model"]:
        raise ValueError("configs/pricing.yaml is for a different model than the evaluation")
    methods = evaluation["methods"]
    lines = [
        f"Provider `{evaluation['provider']}`, answers by `{evaluation['model']}`, judged by "
        f"`{evaluation['judge_model']}`, {evaluation['questions']} questions.",
        "",
        "| Metric | " + " | ".join(methods) + " |",
        "|---" * (len(methods) + 1) + "|",
    ]
    rows = [
        ("Fully correct (answerable)", "answerable_fully_correct"),
        ("Right passage retrieved", "context_hit_rate"),
        ("Wrongly refused", "false_refusals"),
        ("Correctly refused (unanswerable)", "correct_refusals"),
    ]
    for label, key in rows:
        lines.append(f"| {label} | " + " | ".join(_frac(m[key]) for m in methods.values()) + " |")

    size = 200
    lines += ["", f"Retrieval only, chunk size {size} (no LLM):", "",
              "| Method | hit@5 | MRR | ms/query |", "|---|---|---|---|"]
    for cell in retrieval["cells"]:
        if cell["size"] != size:
            continue
        # ":raw" keys are follow-ups before rewriting; the report does not count them
        skip = set(retrieval["sizes"][str(size)]["unreachable"])
        ranks = [r for k, r in cell["ranks"].items() if ":" not in k and k not in skip]
        hits = sum(1 for r in ranks if r is not None and r <= 5)
        mrr = sum(1 / r for r in ranks if r) / len(ranks)
        lines.append(f"| {cell['method']} | {hits}/{len(ranks)} | {mrr:.3f} "
                     f"| {cell['ms_per_query']:.0f} |")

    tokens = methods[method]["tokens_per_question"]
    cost = 100 * (
        tokens["input_tokens"] * pricing["input_usd_per_million"]
        + tokens["output_tokens"] * pricing["output_usd_per_million"]
    ) / 1_000_000
    lines += ["", f"**Cost:** about ${cost:.3f} per 100 questions on the paid tier "
              f"(prices checked {pricing['checked_on']}), from "
              f"{tokens['input_tokens']} input and {tokens['output_tokens']} output tokens per "
              "question. Follow-up question rewriting adds an LLM call that is not included."]
    return "\n".join(lines)


def main() -> int:
    readme = ROOT / "README.md"
    text = readme.read_text(encoding="utf-8")
    if START not in text or END not in text:
        print(f"README.md needs the markers {START} and {END}", file=sys.stderr)
        return 1
    block = render(
        json.loads((ROOT / "docs/evaluation.json").read_text(encoding="utf-8")),
        json.loads((ROOT / "docs/retrieval_eval.json").read_text(encoding="utf-8")),
        yaml.safe_load((ROOT / "configs/pricing.yaml").read_text(encoding="utf-8")),
        yaml.safe_load((ROOT / "configs/config.yaml").read_text(encoding="utf-8"))
        ["retrieval"]["method"],
    )
    head, rest = text.split(START, 1)
    tail = rest.split(END, 1)[1]
    readme.write_text(f"{head}{START}\n{block}\n{END}{tail}", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())