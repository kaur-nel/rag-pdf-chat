# Retrieval evaluation

Generated 2026-12-27 by `python -m rag.eval_grid`. No LLM was called.

## Setup

- Embedding model: `sentence-transformers/all-MiniLM-L6-v2` (reads at most 256 tokens, so chunks cannot be larger)
- Documents: attention.pdf, nist_ai_rmf.pdf, nist_csf.pdf (all indexed together in one session)
- Questions scored: 36 answerable (30 standard, 6 follow-ups in their standalone form); 6 unanswerable questions are not scored here
- Hit rule: the chunk is from the right document and contains every `must_contain` phrase of the question
- Overlap: 20% of the chunk size; top-k depth 8; candidate pool 20

| chunk size | overlap | chunks | unreachable questions |
| --- | --- | --- | --- |
| 128 | 26 | 465 | none |
| 200 | 40 | 309 | none |
| 254 | 51 | 254 | none |

## All methods, chunk sizes and top-k

`scored` is the number of questions counted at that size (unreachable ones are left out). Cells are hits / scored.

| method | size | scored | hit@1 | hit@3 | hit@5 | hit@8 | MRR | ms/query |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dense | 128 | 36 | 18/36 | 24/36 | 25/36 | 25/36 | 0.576 | 34 |
| dense_mmr | 128 | 36 | 18/36 | 23/36 | 27/36 | 30/36 | 0.607 | 109 |
| bm25 | 128 | 36 | 22/36 | 30/36 | 32/36 | 33/36 | 0.719 | 5 |
| hybrid | 128 | 36 | 21/36 | 25/36 | 29/36 | 31/36 | 0.659 | 38 |
| dense_rerank | 128 | 36 | 26/36 | 30/36 | 31/36 | 32/36 | 0.783 | 1007 |
| hybrid_rerank | 128 | 36 | 27/36 | 31/36 | 33/36 | 35/36 | 0.818 | 1049 |
| dense | 200 | 36 | 17/36 | 23/36 | 27/36 | 29/36 | 0.576 | 27 |
| dense_mmr | 200 | 36 | 17/36 | 21/36 | 23/36 | 28/36 | 0.552 | 109 |
| bm25 | 200 | 36 | 27/36 | 31/36 | 34/36 | 34/36 | 0.826 | 4 |
| hybrid | 200 | 36 | 22/36 | 28/36 | 31/36 | 33/36 | 0.703 | 35 |
| dense_rerank | 200 | 36 | 29/36 | 31/36 | 33/36 | 33/36 | 0.846 | 1456 |
| hybrid_rerank | 200 | 36 | 29/36 | 32/36 | 35/36 | 36/36 | 0.860 | 1528 |
| dense | 254 | 36 | 17/36 | 25/36 | 31/36 | 32/36 | 0.607 | 32 |
| dense_mmr | 254 | 36 | 17/36 | 20/36 | 25/36 | 31/36 | 0.563 | 108 |
| bm25 | 254 | 36 | 29/36 | 34/36 | 34/36 | 35/36 | 0.860 | 4 |
| hybrid | 254 | 36 | 23/36 | 31/36 | 33/36 | 33/36 | 0.764 | 34 |
| dense_rerank | 254 | 36 | 28/36 | 33/36 | 34/36 | 34/36 | 0.853 | 1839 |
| hybrid_rerank | 254 | 36 | 27/36 | 34/36 | 35/36 | 35/36 | 0.853 | 1944 |

## Best configuration by hit@5

`hybrid_rerank` at chunk size 200: hit@5 35/36, MRR 0.860. Differences of one or two questions are within noise at this sample size.

### Per document

| document | scored | hit@1 | hit@3 | hit@5 | hit@8 | MRR |
| --- | --- | --- | --- | --- | --- | --- |
| attention.pdf | 12 | 10/12 | 11/12 | 12/12 | 12/12 | 0.892 |
| nist_ai_rmf.pdf | 12 | 11/12 | 12/12 | 12/12 | 12/12 | 0.944 |
| nist_csf.pdf | 12 | 8/12 | 9/12 | 11/12 | 12/12 | 0.744 |

### Questions not in the top 5

c09

## Current app default

`hybrid` at chunk size 200, top-k 5: hit@5 31/36, MRR 0.703.

Not in the top 5: a05, r11, c04, c08, c09

## Follow-up questions: raw vs rewritten

Chunk size 200. 'raw' is the elliptical text the user types; 'standalone' is the same question written in full, which is what the rewrite step aims to produce.

| method | follow-ups | hit@5 raw | hit@5 standalone | MRR raw | MRR standalone |
| --- | --- | --- | --- | --- | --- |
| dense | 6 | 5/6 | 4/6 | 0.450 | 0.500 |
| dense_mmr | 6 | 2/6 | 4/6 | 0.271 | 0.472 |
| bm25 | 6 | 6/6 | 6/6 | 0.528 | 0.792 |
| hybrid | 6 | 5/6 | 5/6 | 0.667 | 0.750 |
| dense_rerank | 6 | 5/6 | 5/6 | 0.750 | 0.750 |
| hybrid_rerank | 6 | 6/6 | 6/6 | 0.833 | 0.806 |

## Top-1 dense similarity

Chunk size 200. If the two groups did not overlap, a similarity cutoff could help the app abstain; the ranges show whether they do.

| questions | n | min / median / max |
| --- | --- | --- |
| answerable | 36 | 0.45 / 0.67 / 0.82 |
| unanswerable | 6 | 0.43 / 0.55 / 0.67 |
