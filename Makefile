.PHONY: lint test check eval-injection eval-set eval-retrieval eval-answers eval-judge

lint:
	python -m ruff check .

test:
	python -m pytest -q

check: lint test

# real Gemini calls: about 40 requests, a few minutes at 10 per minute
eval-injection:
	python -m rag.eval_injection

# checks every question of the evaluation set against the PDFs in data/raw (no API calls)
eval-set:
	python -m rag.eval_set

# retrieval grid: chunk size x method, hit-rate@k and MRR (no API calls; writes docs/retrieval_eval.md and .json)
eval-retrieval:
	python -m rag.eval_grid

# asks the real LLM every evaluation question (resumable; --max-requests limits one run).
# Run it repeatedly until it says everything is done. Example: make eval-answers ARGS="--max-requests 30"
eval-answers:
	python -m rag.eval_answers $(ARGS)

# judges the saved answers with the LLM (resumable) and writes docs/evaluation.md and .json
eval-judge:
	python -m rag.eval_judge $(ARGS)

# rebuilds the results block in README.md from docs/*.json
readme:
	python scripts/build_readme.py