# RAG answer evaluation

Provider `gemini`, answers by `gemini-3.5-flash-lite`, judged by `gemini-3.5-flash-lite`. 42 questions.

| Metric | hybrid_rerank | hybrid | bm25 |
|---|---|---|---|
| Passage in the excerpts (answerable) | 34/36 (94%) | 30/36 (83%) | 33/36 (92%) |
| MRR of that passage | 0.826 | 0.666 | 0.806 |
| Fully correct (answerable, refusals count against) | 34/36 (94%) | 32/36 (89%) | 33/36 (92%) |
| Wrongly refused (answerable) | 2/36 (6%) | 4/36 (11%) | 3/36 (8%) |
| Correctly refused (unanswerable) | 6/6 (100%) | 6/6 (100%) | 6/6 (100%) |
| Faithful to the excerpts (answers given) | 34/34 (100%) | 32/32 (100%) | 33/33 (100%) |
| Relevant (answers given) | 34/34 (100%) | 32/32 (100%) | 33/33 (100%) |
| Valid citations (answers given) | 34/34 (100%) | 32/32 (100%) | 33/33 (100%) |
| Errors | 0 | 0 | 0 |
| Input / output tokens per question | 1184 / 32 | 1101 / 30 | 1150 / 30 |

## Answers that were not fully right

### hybrid_rerank

- `c09`: abstained
- `c11`: abstained

### hybrid

- `a05`: abstained
- `c04`: abstained
- `c08`: abstained
- `c09`: abstained

### bm25

- `r01`: abstained
- `c04`: abstained
- `c09`: abstained

## Limitations

- Correctness, faithfulness and relevance come from an LLM judge with a fixed rubric. A judge from the same model family as the answerer can share its mistakes.
- The question set is small, so one question moves a rate by several points.
- One run per question; answers can differ between runs.

Reproduce with `make eval-answers` and `make eval-judge`.
