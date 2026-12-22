.PHONY: lint test check eval-injection eval-set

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