---
title: "Medical guidelines assistant: how it works, step by step"
subtitle: "Portfolio project 5: question answering over documents with LLMs (RAG)"
author: "Saif Eddine Ben Smida"
date: "December 2026"
---

# 1. What the project does

You type a question such as *"At what blood pressure should drug treatment start?"* or
*"Combien de minutes d'activité physique pour les enfants ?"*. The assistant:

1. searches three public WHO guidelines (184 pages, English and French),
2. picks the few passages that answer the question,
3. asks a large language model (Gemini) to write a short answer **using only those passages**,
4. shows the document and **page number** for every fact, and
5. answers *"I could not find the answer in the provided WHO documents"* when the documents don't cover the question.

This pattern is called **RAG (Retrieval-Augmented Generation)**: first *retrieve* the right text, then let the model *generate* an answer from it.

**Why it matters for a job.** In 2026, data scientist and AI engineer job posts in Tunisia and remote keep asking for the same
skills: RAG, embeddings, vector databases, reranking, LLM evaluation, structured outputs, FastAPI, Docker and monitoring.
This project shows all of them in one place, and above all it shows that you **measure** quality instead of trusting a demo.

# 2. The big picture

```
Question ─┬─> Dense search (bge-m3 vectors in Qdrant) ─┐
          └─> Keyword search (BM25) ───────────────────┴─> Fusion (RRF) ─> top 20
top 20 ─> Reranker (bge-reranker-v2-m3) ─> top 5 with a score
best score too low?  ── yes ─> "Not in the documents" (no LLM call)
                     └─ no ──> Gemini writes JSON: answer + citations
JSON ─> check each citation (passage exists? quote really there?) ─> answer with pages
```

Each box is a small Python file in `src/medrag/`. The next sections explain them one by one.

# 3. Step 1: the documents

**File:** `configs/documents.yaml`, `scripts/download_docs.py`

| Document | Language | Pages |
|---|---|---|
| Guideline for the pharmacological treatment of hypertension in adults (2021) | English | 58 |
| WHO guidelines on physical activity and sedentary behaviour (2020) | English | 103 |
| Lignes directrices de l'OMS sur l'activité physique et la sédentarité : en un coup d'œil (2020) | French | 23 |

*(Page counts are pages with text.)*

**Why these?** They are real medical documents, they are public, and they have a clear licence
(Creative Commons CC BY-NC-SA 3.0 IGO: you may reuse them for non-commercial work if you credit WHO).
The French booklet repeats the English physical activity recommendations, which lets us test
**cross-language search**.

**Good practice:** the PDFs are *not* committed to Git. A script downloads them and checks that the file really starts
with `%PDF`. The YAML file keeps the source page and licence of each document, so anyone can check where the data comes from.

# 4. Step 2: reading the PDFs and cutting them into chunks

**Files:** `documents.py`, `chunking.py`

1. **Read each page** with PyMuPDF and keep its page number.
2. **Clean the text a little**: join words broken by a hyphen at the end of a line ("antihyper-" + new line + "tensive" becomes "antihypertensive") and remove extra spaces.
3. **Cut each page into chunks** of about 1200 characters, with 200 characters of overlap.

**Why chunks?** A model can only read a limited amount of text, and search works better on short, focused passages than on whole pages.

**Why overlap?** If an important sentence sits at the border between two chunks, the overlap makes sure it appears complete in at least one of them.

**Why never cross a page?** So that every chunk has exactly **one** page number. When the system cites
"page 19", that is exactly where the reader will find the sentence. The chunker cuts at sentence ends, not in the middle of words.

Result: the 184 pages become a few hundred chunks.

# 5. Step 3: embeddings with bge-m3 (search by meaning)

**File:** `embeddings.py`

An **embedding** is a list of numbers (here 1024 numbers) that represents the *meaning* of a text.
Texts with similar meanings get vectors that point in similar directions. We measure this with
**cosine similarity** (1 = same direction, 0 = unrelated).

We use **BAAI/bge-m3** because:

- it is **multilingual** (100+ languages): the French question *"objectif de pression artérielle"* lands close to the English passage *"target blood pressure"*;
- it is free and runs on a normal CPU;
- it handles passages up to 8192 tokens (we cap at 512 for speed).

You already know this idea from deep learning: it is like the feature vector at the end of a CNN, but for text.

# 6. Step 4: the vector database (Qdrant)

**File:** `stores.py`

**Qdrant** stores every chunk's vector together with its text, document id and page. Given the vector of a question,
it returns the closest chunks very fast.

- On your laptop, Qdrant runs **embedded** (a folder on disk, no server needed).
- With Docker Compose, it runs as a real **server**, like in a company.

The code doesn't change: only the `QDRANT_URL` setting does.

# 7. Step 5: keyword search with BM25

**File:** `stores.py`, `text.py`

Meaning-based search has a weakness: exact terms. Numbers like "130–139 mmHg" or drug names like "telmisartan"
are sometimes "blurred" in the vector. **BM25** is the classic search-engine formula: it scores a chunk higher when it
contains the question's words, especially rare words, and it doesn't over-reward long chunks.

Our tokenizer lowercases, removes accents (so *activité* = *activite*) and drops very common words in English and French (*the, of, le, des...*).

# 8. Step 6: combining both searches (Reciprocal Rank Fusion)

**File:** `retrieval.py`

We now have two ranked lists: one from meaning, one from keywords. Their scores are on different scales
(cosine around 0.6, BM25 around 12), so we can't simply add them. **Reciprocal Rank Fusion (RRF)** uses only the **ranks**:

```
score(chunk) = sum over the two lists of  1 / (60 + rank of the chunk in that list)
```

*Example:* a chunk ranked 1st by BM25 and 3rd by dense search gets 1/61 + 1/63 = 0.0323. A chunk ranked 1st by only
one list gets 1/61 = 0.0164. Chunks that **both** searches like rise to the top. This is called **hybrid search**.

# 9. Step 7: the reranker (a second, sharper opinion)

**File:** `retrieval.py`

Embeddings encode the question and the passage **separately** (a "bi-encoder"), which is fast but approximate.
A **cross-encoder reranker** reads the question and the passage **together** and outputs one relevance score between 0 and 1.
It is much more accurate, but slower, so we only use it on the 20 candidates from hybrid search and keep the best 5.

We use **BAAI/bge-reranker-v2-m3**, also multilingual.

# 10. Step 8: the guardrail ("not in the documents")

**File:** `pipeline.py`

If even the **best** passage gets a low reranker score, the documents probably don't contain the answer.
In that case we return *"I could not find the answer in the provided WHO documents"* (or the French version) **without calling the LLM**.

Two benefits: no invented answer, and no wasted API call. The threshold (`MIN_RERANK_SCORE`) is chosen from the evaluation
(see section 13): we look at how many "not covered" questions are refused and how many good questions are wrongly refused.

# 11. Step 9: generating the answer with Gemini (structured output)

**File:** `generation.py`

The model receives numbered passages and strict rules:

1. use only the passages;
2. if they don't contain the answer, say so;
3. answer in the question's language;
4. put the passage number after each fact, like [2];
5. add, for each passage used, a short quote copied word for word.

With LangChain's `with_structured_output`, Gemini must return JSON matching this schema (a Pydantic class):

```python
class LLMAnswer(BaseModel):
    found_in_documents: bool
    answer: str
    citations: list[Citation]  # Citation = {source: int, quote: str}
```

**Why structured output?** Because code can check JSON. Free text can't be checked reliably.

**Citation check (second guardrail).** For every citation, the code verifies that the passage number exists and that the quote
really appears in that passage (ignoring case, accents and spaces). Each citation is marked *verified* or not. If the model claims
an answer but gives no valid citation, the system returns "not found" instead.

**Why Gemini?** Its free tier costs nothing and runs on any PC. The model name is a setting (`GEMINI_MODEL`,
default `gemini-flash-latest`), so you can switch models without touching the code. The temperature is 0 so answers are stable.

# 12. Step 10: serving it (FastAPI, Streamlit, Docker)

**Files:** `api.py`, `app/streamlit_app.py`, `docker/`, `docker-compose.yml`

- **FastAPI** exposes `POST /ask` with `{"question": ..., "pipeline": "improved" | "naive"}` and returns the answer, citations and latency.
  Requests and responses are validated by Pydantic (a 2-character question is rejected with error 422). Interactive docs are at `/docs`.
- **Streamlit** gives a simple web page with example questions and the sources under each answer.
- **Docker Compose** starts three containers: Qdrant, the API (CPU-only PyTorch to keep the image smaller) and the UI.
  Model weights are kept in a volume, so they download only once.
- **Langfuse** (optional): if you add Langfuse keys to `.env`, every Gemini call is traced (prompt, answer, time, tokens).
  This is the "monitoring" part that job posts ask for.

# 13. Step 11: evaluation (the most important part)

**Files:** `eval/questions.jsonl`, `evaluation.py`, `scripts/evaluate.py`, `.github/workflows/evaluate.yml`

## The question set

61 questions written by hand from the documents:

- 20 about hypertension, 18 about physical activity (English);
- 12 in French, including 3 French questions whose answer is only in the **English** hypertension guideline;
- 11 questions the documents **don't** cover (malaria, vaccines, antibiotics, dengue...).

Each answerable question has a reference answer and its **gold pages**: every page that contains the answer.

## Retrieval metrics (no LLM needed)

- **Recall@k**: the share of questions where at least one gold page is among the top *k* passages.
  If Recall@5 is 90%, the model sees the right page for 9 questions out of 10.
- **MRR@10** (Mean Reciprocal Rank): for each question, 1 / (rank of the first correct passage). Rank 1 gives 1, rank 2 gives 0.5,
  rank 4 gives 0.25, not found in the top 10 gives 0. Then we average. It rewards putting the right passage **first**.

We compare four retrievers: dense only (the *naive* baseline), BM25 only, hybrid, and hybrid + reranker (the *improved* pipeline).

## Answer metrics (Gemini as a judge)

- **Correctness**: does the answer give the same key facts as the reference? (1, 0.5 or 0)
- **Faithfulness**: what share of the answer's claims are supported by the passages it was given? (catches made-up facts)
- **Cited right page**: is at least one citation on a gold page?
- **Quotes verified**: share of quotes found word for word in their passage.
- **Refusal accuracy**: share of "not covered" questions where the system correctly said it couldn't find the answer.

Using an LLM to grade answers is called **LLM-as-a-judge**. It is cheaper than human grading but not perfect,
so the retrieval metrics (which need no LLM) are the most reliable numbers.

## Results

These numbers come from a real run on GitHub's servers (23 December 2026).

**Retrieval** (50 answerable questions):

| Retriever | Recall@1 | Recall@3 | Recall@5 | MRR@10 | Time per question |
|---|---|---|---|---|---|
| Dense only (naive baseline) | 76% | 86% | 94% | 0.828 | 0.3 s |
| BM25 only | 60% | 78% | 88% | 0.711 | <0.01 s |
| Hybrid (dense + BM25) | 80% | 92% | 96% | 0.875 | 0.3 s |
| Hybrid + reranker (improved) | 94% | 98% | 98% | 0.962 | 26 s on CPU |

**How to read it.**

- Even the naive version usually has the right page *somewhere* in its top 5 (94%). The real gain is the **order**:
  with the reranker, the right page is **first** for 94% of questions instead of 76%. That matters because the
  model pays most attention to the first passages, and because citations become more precise.
- BM25 alone is the weakest, and it fails on the French questions whose answer is in the English document
  (different words, so no keyword match). Dense search handles those because bge-m3 is multilingual.
  Hybrid search keeps the best of both.
- The price is speed. The cross-encoder needs about 26 seconds per question on a CPU because it reads 20
  passages with the question. In a real product you would use a GPU, a smaller reranker, or fewer candidates.

**Refusals.** For the 50 answerable questions, the best reranker score was always at least 0.73. For the 11
off-topic questions it was at most 0.044. So a threshold anywhere between 0.05 and 0.5 refused all off-topic
questions and none of the good ones. We chose 0.2, in the middle of the gap. Be honest about one thing: the
threshold was chosen on the same 61 questions, so new kinds of off-topic questions could behave differently.

**Answers.** The answer metrics (correctness, faithfulness, citations) need a Gemini API key, so they were not run
for this report. The code is ready: add your key and run `python scripts/evaluate.py --answers`.
No answer numbers are shown here until a real run produces them.

# 14. Step 12: code quality

- **Tests** (`tests/`): 19 tests with tiny fake models (a hashing "embedder", a word-overlap "reranker", a fake Gemini),
  so they run in seconds without downloading anything. They check chunking, fusion, reranking, the guardrails,
  citation checks, the API and the evaluation file itself.
- **CI** (`.github/workflows/ci.yml`): every push runs `ruff` (style and common bugs) and `pytest` on GitHub.
- **Evaluate workflow**: runs the whole pipeline on GitHub's machines and saves the results as a file you can download from the run page (*Artifacts*).
- **Settings** in one place (`config.py`, read from `.env`), and **no secret** in the code: the API key lives only in your `.env`
  file or in a GitHub secret.

# 15. How to run it

See the README for all commands. The short version:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[models,ui,dev]"
cp .env.example .env            # paste your Gemini key here
python scripts/download_docs.py
python scripts/build_index.py
python scripts/ask.py "What is the target blood pressure for patients without comorbidities?"
```

**Getting a Gemini key:** sign in to Google AI Studio, choose "Get API key", create a key, and paste it after
`GEMINI_API_KEY=` in your `.env` file. Never put the key in the code or in a commit.

# 16. Limitations and next steps

**Limitations**

- 61 questions is small: treat differences of a few points as noise.
- Tables and figures are read as plain text.
- The judge and the generator are the same model family.
- The free Gemini tier has daily limits.

**Ideas to go further**

- Use bge-m3's own *sparse* vectors in Qdrant instead of a separate BM25 index.
- Add query rewriting (turn a vague question into a precise search) and compare.
- Extract tables with a layout-aware parser.
- Add more WHO guidelines (antenatal care, diabetes) and grow the test set to 200 questions.
- Run the answer evaluation with a different judge model to reduce bias.

# 17. Questions an interviewer may ask you

**Why not just give the whole PDF to the model?** Long prompts cost more, are slower, and models miss details in the middle of long texts.
Retrieval also gives page-level citations, which a reviewer can check.

**Why hybrid search?** Dense search understands meaning and other languages; BM25 catches exact numbers and drug names.
Together they find more right passages than either alone (see the results table).

**What does the reranker add?** It reads question and passage together, so it orders the candidates better. It is slower, so we use it only on the top 20.

**How do you stop hallucinations?** Three layers: the prompt forbids outside knowledge, the reranker-score guardrail refuses
off-topic questions, and the code verifies every citation quote. Faithfulness is then measured with an LLM judge.

**How did you evaluate?** A hand-made set of 61 questions with gold pages; Recall@k and MRR for retrieval; correctness,
faithfulness and refusal accuracy for answers; and a naive baseline to compare against.

**How would you put it in production?** The Docker Compose setup is the start: Qdrant as a server, the API behind a load balancer,
Langfuse tracing, the evaluation workflow run on every change to catch regressions, and a feedback button to grow the test set.
