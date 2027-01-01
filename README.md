# Chat with your PDFs (RAG)

**Live demo:** https://rag-pdf-chat-b.streamlit.app/

[Watch the demo video](docs/demo.mp4)

Upload PDFs, ask questions and get answers that cite their sources. If the documents do not
contain the answer, the app says so.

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
5. Summary requests skip search and use the opening chunks of each document.

## Scope

This app answers questions from the PDFs you upload. It is not a general chatbot.

**Works best for**

- Specific questions that use words found in the document, such as "What value of warmup_steps
  did the Transformer training use?"
- Follow-up questions, such as "And how many does the decoder have?"
- A short overview, such as "Summarize this document"

**Outside its scope**

- **General knowledge.** Questions the documents don't cover, such as "What is the capital of
  France?", should get "I don't know based on the documents."
- **Vague questions.** "Tell me more" or "Is it good?" may be refused or answered poorly,
  especially without earlier context.
- **Different wording.** Search matches keywords, so a question that uses synonyms may miss an
  answer that is there.
- **Whole-document analysis.** Answers use only a few excerpts, so counting, listing every
  mention or comparing entire documents is unreliable.
- **Full summaries.** Summaries cover only the opening sections and are recognized only for
  common English phrasings.
- **Scanned pages, images and charts.** There is no OCR or image reading, and tables may be read
  poorly.

**Demo limits:** up to 5 documents, 1,000 characters per question and 20 questions per session.
English documents work best.

**Tip:** name the thing you are asking about, and check the cited page before relying on an
answer.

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
run `make eval-retrieval`, then:

```bash
python -m rag.eval_answers --methods hybrid_rerank hybrid bm25
python -m rag.eval_judge --methods hybrid_rerank hybrid bm25
python scripts/build_readme.py
```

## Recommendation and audience

**For:** an engineering lead choosing the retrieval method for an internal document Q&A tool.

**Decision:** use `bm25`. It came within one fully correct answer of `hybrid_rerank` (see the
table above), and its retrieval is far faster.

**Caveats:** `hybrid_rerank` still scored highest. The methods were compared on the same small
question set, so a one-answer gap is not conclusive. BM25 matches words, so it may do worse on
questions phrased differently from the documents. The question set also had no summary requests:
manual testing showed they were refused, so they are now handled separately.

**Next action:** compare BM25 and `hybrid_rerank` on new, paraphrased questions.

## Limitations

- The LLM judge is from the same model family as the answerer and can share its mistakes.
- Scanned PDFs are rejected (no OCR), and tables and images are not handled specifically.
- Uploaded documents are removed when the app restarts.
- Excerpts are sent to the Gemini API. On the free tier Google may use them to improve its
  products, so do not upload private documents.
- The PII warning uses pattern matching and can miss personal data.
- The injection tests cover hand-written attacks only and do not prove the app is safe.
- In testing, the model sometimes followed a planted instruction to add an image link. The app
  shows answers as plain text, so the image is not loaded, but the link text can still appear.
- The local Ollama provider is not implemented.

## Next steps

Unseen-question evaluation and a FastAPI backend.