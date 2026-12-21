.PHONY: lint test check eval-injection

lint:
	python -m ruff check .

test:
	python -m pytest -q

check: lint test

# real Gemini calls: about 40 requests, a few minutes at 10 per minute
eval-injection:
	python -m rag.eval_injection