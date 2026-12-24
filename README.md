# 🩺 Medical guidelines assistant — cited RAG over WHO guidelines

Ask a question in **English or French**. The assistant answers **only from public WHO guideline PDFs**,
cites the **document and page** of every fact, and says *"not in the documents"* when it can't find the answer.
The project is built around **measuring** quality, not just demoing it: a hand-written evaluation set
compares a naive pipeline with an improved one.

> Not medical advice. A portfolio project that shows retrieval-augmented generation (RAG) done carefully.

## The problem

A plain "chat with a PDF" demo fails in three ways that matter in medicine:

1. it misses the right passage when the question uses exact terms (drug names, "130–139 mmHg"),
2. it answers from the model's memory instead of the documents, and
3. it never says "I don't know".

This project fixes each one and shows the effect with numbers.

## Architecture

```mermaid
flowchart LR
    Q[Question EN/FR] --> D[Dense search<br/>bge-m3 + Qdrant]
    Q --> B[Keyword search<br/>BM25]
    D --> F[Fusion<br/>Reciprocal Rank Fusion]
    B --> F
    F -->|top 20| R[Reranker<br/>bge-reranker-v2-m3]
    R -->|top 5 + score| G{Best score<br/>above threshold?}
    G -- no --> N[“Not in the documents”<br/>no LLM call]
    G -- yes --> L[Gemini<br/>structured output:<br/>answer + citations]
    L --> V[Check citations:<br/>passage exists,<br/>quote really in it]
    V --> A[Answer with<br/>document + page]
```

| Stage | Choice | Why |
|---|---|---|
| Documents | 3 WHO guidelines (hypertension 2021, physical activity 2020, French "at a glance" 2020), 184 pages | public, CC BY-NC-SA 3.0 IGO, English + French |
| Chunking | page-aware, ~1200 characters, 200 overlap | a chunk never crosses a page, so each citation has one page |
| Dense search | `BAAI/bge-m3` in Qdrant | multilingual: a French question finds an English passage |
| Keyword search | BM25 (accent- and stop-word-aware) | exact terms like "amlodipine" or "≥160 mmHg" |
| Fusion | Reciprocal Rank Fusion (k=60) | merges rankings without comparing incompatible scores |
| Reranker | `BAAI/bge-reranker-v2-m3` cross-encoder | reads question and passage together; much sharper ordering |
| Guardrail | refuse when the best reranker score is low | saves an LLM call and avoids made-up answers |
| Generation | Gemini (free tier) via LangChain `with_structured_output` | JSON answer + citations that the code can verify |
| Serving | FastAPI `/ask`, Streamlit page, Docker Compose (API + UI + Qdrant) | |
| Ops | pytest (no models needed), GitHub Actions CI, evaluation workflow, optional Langfuse tracing | |

## Evaluation results

Measured on 61 hand-written questions (50 answerable, 11 not covered by the documents), on
GitHub Actions CPUs, run of 23 December 2026. Full output: [`eval/results/results.md`](eval/results/results.md).

**Retrieval: is a correct page among the top k passages?**

| Retriever | Recall@1 | Recall@3 | Recall@5 | MRR@10 | Time per question |
|---|---|---|---|---|---|
| Dense only (naive baseline) | 76% | 86% | 94% | 0.828 | 0.3 s |
| BM25 only | 60% | 78% | 88% | 0.711 | <0.01 s |
| Hybrid (dense + BM25, RRF) | 80% | 92% | 96% | 0.875 | 0.3 s |
| **Hybrid + reranker (improved)** | **94%** | **98%** | **98%** | **0.962** | 26 s on CPU |

- The reranker moves the right page to **first place for 94% of questions** (76% for the naive baseline).
- The 3 French questions answered only by the English hypertension guideline are found by dense search;
  BM25 alone misses 2 of them, which is why the hybrid needs the multilingual embeddings.
- The cost is speed: the cross-encoder takes about 26 s per question on GitHub's CPU (it scores 20 passages).
  A GPU, a smaller reranker or fewer candidates would cut this.

**Refusing questions the documents don't cover** (guardrail on the best reranker score, before any LLM call)

The best score for answerable questions was never below 0.73; for the 11 off-topic questions it was never above 0.044.
Any threshold from 0.05 to 0.5 refused **all 11 off-topic questions and none of the 50 answerable ones**.
The default is set to 0.2, in the middle of that gap. Note that it was chosen on this same small set.

**Answer quality (Gemini as judge):** not run yet, because it needs a Gemini API key. The code and workflow are ready:
add the key as described below and run `python scripts/evaluate.py --answers` (or the *Evaluate* workflow with *answers* ticked).
It reports correctness, faithfulness, citation-page accuracy, verified-quote rate and refusal accuracy for the naive and improved pipelines.

## Run it yourself

You need Python 3.10+ and a free Gemini API key from Google AI Studio.

```bash
git clone https://github.com/wizstephan/medical-guidelines-rag.git
cd medical-guidelines-rag
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[models,ui,dev]"
cp .env.example .env        # then open .env and paste your GEMINI_API_KEY

python scripts/download_docs.py      # 1. download the WHO PDFs (~6 MB)
python scripts/build_index.py        # 2. chunk + embed + store (first run downloads ~4 GB of models)
python scripts/ask.py "At what blood pressure should treatment start?"
```

API and web page:

```bash
uvicorn medrag.api:app --port 8000          # docs at http://localhost:8000/docs
streamlit run app/streamlit_app.py          # page at http://localhost:8501
```

With Docker:

```bash
docker compose run --rm api sh -c "python scripts/download_docs.py && python scripts/build_index.py"
docker compose up --build
```

Evaluation:

```bash
python scripts/evaluate.py             # retrieval metrics, no API key needed
python scripts/evaluate.py --answers   # + answers judged by Gemini (about 200 calls; free-tier limits apply)
```

Or on GitHub: **Actions → Evaluate → Run workflow**. To include answer quality, add your key as a
repository secret named `GEMINI_API_KEY` (Settings → Secrets and variables → Actions) and tick *answers*.
When the run finishes, download `eval-results` from the run page (under *Artifacts*).

## Project layout

```
configs/documents.yaml     which PDFs to use (with licence and source page)
src/medrag/                the library: chunking, indexes, retrievers, generation, pipeline, API, evaluation
scripts/                   download_docs, build_index, ask, evaluate
app/streamlit_app.py       web page
eval/questions.jsonl       61 hand-written questions with reference answers and gold pages
eval/results/              evaluation results of the run reported above
docs/explanation.pdf       step-by-step explanation of the project in simple English
tests/                     unit tests with small fake models (run in seconds)
```

## Limitations

- 61 questions is a small test set; a difference of a few points is within noise.
- Only text is indexed. Tables and figures are read as plain text, so table-heavy questions are harder.
- The LLM judge is the same model family as the generator, which can be lenient with its own style.
- Gemini's free tier has daily limits and may use prompts to improve Google's products; don't send private data.
- The documents are guidelines for health workers. Answers are not personal medical advice.

## Licences

Code: MIT. Documents: © World Health Organization, CC BY-NC-SA 3.0 IGO. They are downloaded by
`scripts/download_docs.py` and are not stored in this repository (the `data-snapshot` branch, used
only to write the evaluation questions, holds extracted page text under the same licence).
