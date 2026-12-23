# Evaluation results

Run: 2026-12-23 18:47 UTC · questions: 61 (50 answerable, 11 not in the documents)

## Retrieval (is the right page in the top k passages?)

| Retriever | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR@10 | s/query |
|---|---|---|---|---|---|---|
| dense | 76.0% | 86.0% | 94.0% | 98.0% | 0.828 | 0.26 |
| bm25 | 60.0% | 78.0% | 88.0% | 94.0% | 0.711 | 0.00 |
| hybrid | 80.0% | 92.0% | 96.0% | 100.0% | 0.875 | 0.26 |
| hybrid+rerank | 94.0% | 98.0% | 98.0% | 100.0% | 0.962 | 25.72 |

## Refusing questions the documents don't cover (reranker score threshold)

| Threshold | Unanswerable correctly refused | Answerable wrongly refused |
|---|---|---|
| 0.01 | 63.6% | 0.0% |
| 0.02 | 81.8% | 0.0% |
| 0.05 | 100.0% | 0.0% |
| 0.1 | 100.0% | 0.0% |
| 0.2 | 100.0% | 0.0% |
| 0.3 | 100.0% | 0.0% |
| 0.5 | 100.0% | 0.0% |

## Answers

Not run (needs GEMINI_API_KEY): `python scripts/evaluate.py --answers`

