# Chat with your PDFs (RAG)

[Watch the demo video](docs/demo.mp4)

Upload PDFs, ask questions and get answers that cite their sources. If the documents do not
contain the answer, the app says so.

**Live demo:** https://rag-pdf-chat-b.streamlit.app/ (it sleeps when unused, so waking it can take a while)

## Problem and data

Finding one fact in long documents is slow, and a general chatbot may answer from memory with no
source. The evaluation uses three public PDFs: "Attention Is All You Need", the NIST AI Risk
Management Framework and the NIST Cybersecurity Framework. The PDFs are not committed.

## Run it

Needs Docker and a Gemini API key. Put the key in `.env` (copy `.env.example`), then:

```bash
docker compose up --build -d
```

Open http://localhost:8501.

## How it works

1. Text is extracted page by page and cut into token-sized chunks that fit the embedding model.
2. BM25 keyword search picks the most relevant chunks. Vector, hybrid and reranked
   retrieval are also available in the config.
3. Gemini answers only from the retrieved excerpts, with citations.
4. Follow-up questions are rewritten using the conversation history.

## Results

<!-- results:start -->
Provider `gemini`, answers by `gemini-3.5-flash-lite`, judged by `gemini-3.5-flash-lite`, 42 questions.

| Metric | hybrid_rerank | hybrid | bm25 |
|---|---|---|---|
| Fully correct (answerable) | 34/36 | 32/36 | 33/36 |
| Right passage retrieved | 34/36 | 30/36 | 33/36 |
| Wrongly refused | 2/36 | 4/36 | 3/36 |
| Correctly refused (unanswerable) | 6/6 | 6/6 | 6/6 |

Retrieval only, chunk size 200 (no LLM):

| Method | hit@5 | MRR | ms/query |
|---|---|---|---|
| dense | 27/36 | 0.576 | 27 |
| dense_mmr | 23/36 | 0.552 | 109 |
| bm25 | 34/36 | 0.826 | 4 |
| hybrid | 31/36 | 0.703 | 35 |
| dense_rerank | 33/36 | 0.846 | 1456 |
| hybrid_rerank | 35/36 | 0.860 | 1528 |

**Cost:** about $0.042 per 100 questions on the paid tier (prices checked 2026-12-29), from 1150 input and 30 output tokens per question. Follow-up question rewriting adds an LLM call that is not included.
<!-- results:end -->

Full reports: [answers](docs/evaluation.md), [retrieval](docs/retrieval_eval.md),
[prompt injection](docs/injection_eval.md). To reproduce, put the three PDFs in `data/raw`, then
use `make eval-retrieval`, `make eval-answers`, `make eval-judge` and `make readme`.

## Recommendation and audience

**For:** an engineering lead choosing the retrieval method for an internal document Q&A tool.

**Decision:** use `bm25`. It came within one fully correct answer of `hybrid_rerank` (see the
table above), and its retrieval is far faster.

**Caveats:** `hybrid_rerank` still scored highest. The methods were compared on the same small
question set, so a one-answer gap is not conclusive. BM25 matches words, so it may do worse on
questions phrased differently from the documents.

**Next action:** compare BM25 and `hybrid_rerank` on new, paraphrased questions.

## Limitations

- The LLM judge is from the same model family as the answerer and can share its mistakes.
- Scanned PDFs are rejected (no OCR), and tables and images are not handled specifically.
- Uploaded documents are removed when the app restarts.
- Excerpts are sent to the Gemini API. On the free tier Google may use them to improve its
  products, so do not upload private documents.
- The PII warning uses pattern matching and can miss personal data.
- The injection tests cover hand-written attacks only and do not prove the app is safe.
- The local Ollama provider is not implemented.

In testing, the model sometimes followed a planted instruction to add an image link. The app shows
answers as plain text, so the image is not loaded, but the link text can still appear.

## Next steps

Unseen-question evaluation and a FastAPI backend.
