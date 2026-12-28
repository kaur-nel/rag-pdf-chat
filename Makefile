.PHONY: lint test check eval-injection eval-set eval-retrieval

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