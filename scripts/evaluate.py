"""Step 3: measure the system on eval/questions.jsonl.

    python scripts/evaluate.py                 # retrieval metrics only (no API key needed)
    python scripts/evaluate.py --answers       # + answer quality, judged by Gemini (needs GEMINI_API_KEY)

Results go to eval/results/.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from medrag.components import RETRIEVER_NAMES, Components, load_real_models
from medrag.config import ROOT, get_settings
from medrag.evaluation import (
    GeminiJudge,
    abstention_table,
    evaluate_retriever,
    load_questions,
    summarize_answers,
)
from medrag.generation import GeminiGenerator

RESULTS = ROOT / "eval" / "results"


def pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"


def run_retrieval(comp: Components, questions, out: dict) -> None:
    answerable = [q for q in questions if q.answerable]
    out["retrieval"], out["retrieval_details"] = {}, {}
    for name in RETRIEVER_NAMES:
        print(f"retrieval: {name} ...", flush=True)
        m, details = evaluate_retriever(comp.retriever(name), answerable)
        out["retrieval"][name] = m
        out["retrieval_details"][name] = details
        print("   ", {k: round(v, 3) if isinstance(v, float) else v for k, v in m.items()})

    # How well does the reranker's top score separate "covered" from "not covered" questions?
    rr = comp.retriever("hybrid+rerank")  # reuses the cached scores from above where it can
    top = {q.id: (rr.retrieve(q.question, 1) or [None])[0] for q in questions}
    a = [top[q.id].score if top[q.id] else 0.0 for q in questions if q.answerable]
    u = [top[q.id].score if top[q.id] else 0.0 for q in questions if not q.answerable]
    out["abstention"] = {
        "answerable_top_scores": a,
        "unanswerable_top_scores": u,
        "table": abstention_table(a, u, [0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5]),
        "configured_threshold": comp.settings.min_rerank_score,
    }


def run_answers(comp: Components, questions, out: dict, sleep: float, pipelines: list[str]) -> None:
    s = comp.settings
    gen = GeminiGenerator(s.gemini_api_key, s.gemini_model, s.llm_temperature)
    judge = GeminiJudge(s.gemini_api_key, s.gemini_model)
    out["answers"], out["answer_details"] = {}, {}
    for kind in pipelines:
        cache_path = RESULTS / f"answers_{kind}.cache.jsonl"
        cache = {}
        if cache_path.exists():
            rows_cached = [json.loads(x) for x in cache_path.read_text().splitlines() if x]
            cache = {r["id"]: r for r in rows_cached}
        pipe = comp.pipeline(kind, gen)
        rows = []
        for q in questions:
            if q.id in cache:
                rows.append(cache[q.id])
                continue
            res = pipe.answer(q.question)
            if not res.abstained_before_llm:
                time.sleep(sleep)
            row = {
                "id": q.id,
                "answerable": q.answerable,
                "question": q.question,
                "answer": res.answer,
                "found": res.found,
                "abstained_before_llm": res.abstained_before_llm,
                "latency_s": res.latency_s,
                "citations": [c.__dict__ for c in res.citations],
                "citation_hit": int(any((c.doc_id, c.page) in q.gold_pages for c in res.citations)),
                "verified_rate": (sum(c.verified for c in res.citations) / len(res.citations))
                if res.citations
                else 0,
                "correctness": 0.0,
                "faithfulness": 0.0,
                "judge_reason": "",
            }
            if q.answerable and res.found:
                passages = "\n\n".join(f"[{c['n']}] {c['text']}" for c in res.contexts)
                j = judge.judge(q.question, q.reference_answer, res.answer, passages)
                row.update(
                    correctness=j.correctness, faithfulness=j.faithfulness, judge_reason=j.reason
                )
                time.sleep(sleep)
            rows.append(row)
            with cache_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"{kind} {q.id}: found={row['found']} correct={row['correctness']}", flush=True)
        out["answers"][kind] = summarize_answers(rows)
        out["answer_details"][kind] = rows


def write_markdown(out: dict, path: Path) -> None:
    lines = [
        f"# Evaluation results\n\nRun: {out['run_at']} · questions: {out['n_questions']} "
        f"({out['n_answerable']} answerable, {out['n_questions'] - out['n_answerable']} not in the documents)\n"
    ]
    lines += [
        "## Retrieval (is the right page in the top k passages?)\n",
        "| Retriever | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR@10 | s/query |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, m in out["retrieval"].items():
        lines.append(
            f"| {name} | {pct(m['recall@1'])} | {pct(m['recall@3'])} | {pct(m['recall@5'])} | "
            f"{pct(m['recall@10'])} | {m['mrr@10']:.3f} | {m['seconds_per_query']:.2f} |"
        )
    lines += [
        "\n## Refusing questions the documents don't cover (reranker score threshold)\n",
        "| Threshold | Unanswerable correctly refused | Answerable wrongly refused |",
        "|---|---|---|",
    ]
    for r in out["abstention"]["table"]:
        lines.append(
            f"| {r['threshold']} | {pct(r['unanswerable_refused'])} | {pct(r['answerable_refused'])} |"
        )
    if "answers" in out:
        lines += [
            "\n## Answers (judged by Gemini)\n",
            "| Pipeline | Correctness | Faithfulness | Answered | Cited right page | Quotes verified | Refused when not covered |",
            "|---|---|---|---|---|---|---|",
        ]
        for kind, m in out["answers"].items():
            lines.append(
                f"| {kind} | {pct(m['correctness'])} | {pct(m['faithfulness'])} | {pct(m['answered_rate'])} | "
                f"{pct(m['citation_page_accuracy'])} | {pct(m['verified_quote_rate'])} | {pct(m['refusal_accuracy'])} |"
            )
    else:
        lines.append(
            "\n## Answers\n\nNot run (needs GEMINI_API_KEY): `python scripts/evaluate.py --answers`\n"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default=str(ROOT / "eval" / "questions.jsonl"))
    ap.add_argument(
        "--answers", action="store_true", help="also generate and judge answers with Gemini"
    )
    ap.add_argument("--pipelines", nargs="+", default=["naive", "improved"])
    ap.add_argument(
        "--sleep", type=float, default=4.0, help="pause between Gemini calls (free tier limits)"
    )
    args = ap.parse_args()

    s = get_settings()
    questions = load_questions(Path(args.questions))
    RESULTS.mkdir(parents=True, exist_ok=True)
    embedder, reranker = load_real_models(s)
    comp = Components.load(s, embedder, reranker)

    out = {
        "run_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "n_questions": len(questions),
        "n_answerable": sum(q.answerable for q in questions),
        "settings": {
            k: getattr(s, k)
            for k in (
                "embedding_model",
                "reranker_model",
                "chunk_size",
                "chunk_overlap",
                "dense_k",
                "bm25_k",
                "rrf_k",
                "rerank_top_n",
                "min_rerank_score",
                "gemini_model",
            )
        },
    }
    run_retrieval(comp, questions, out)
    if args.answers:
        run_answers(comp, questions, out, args.sleep, args.pipelines)

    (RESULTS / "results.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    write_markdown(out, RESULTS / "results.md")
    print((RESULTS / "results.md").read_text())


if __name__ == "__main__":
    main()
