"""Evaluation: retrieval metrics (no LLM needed) and answer metrics (Gemini as a judge)."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from .retrieval import Retriever
from .stores import Hit


# ---------------------------------------------------------------- questions
@dataclass
class EvalQuestion:
    id: str
    question: str
    language: str
    answerable: bool
    reference_answer: str = ""
    gold: list[dict] = field(default_factory=list)  # [{"doc_id": ..., "pages": [..]}]
    kind: str = "fact"

    @property
    def gold_pages(self) -> set[tuple[str, int]]:
        return {(g["doc_id"], int(p)) for g in self.gold for p in g["pages"]}


def load_questions(path: Path) -> list[EvalQuestion]:
    with path.open(encoding="utf-8") as f:
        return [EvalQuestion(**json.loads(line)) for line in f if line.strip()]


# ---------------------------------------------------------------- retrieval
def first_relevant_rank(hits: list[Hit], gold: set[tuple[str, int]]) -> int | None:
    for rank, h in enumerate(hits, start=1):
        if (h.chunk.doc_id, h.chunk.page) in gold:
            return rank
    return None


def retrieval_metrics(ranks: list[int | None], ks=(1, 3, 5, 10)) -> dict:
    """ranks: rank of the first correct page for each question (None = not in top 10)."""
    n = len(ranks)
    out = {f"recall@{k}": sum(1 for r in ranks if r is not None and r <= k) / n for k in ks}
    out["mrr@10"] = sum(1.0 / r for r in ranks if r is not None and r <= 10) / n
    out["n"] = n
    return out


def evaluate_retriever(retriever: Retriever, questions: list[EvalQuestion], k: int = 10):
    ranks, details = [], []
    t0 = time.perf_counter()
    for q in questions:
        hits = retriever.retrieve(q.question, k)
        r = first_relevant_rank(hits, q.gold_pages)
        ranks.append(r)
        details.append(
            {
                "id": q.id,
                "rank": r,
                "top": [(h.chunk.doc_id, h.chunk.page, round(h.score, 4)) for h in hits[:5]],
            }
        )
    m = retrieval_metrics(ranks)
    m["seconds_per_query"] = (time.perf_counter() - t0) / max(len(questions), 1)
    return m, details


def abstention_table(answerable_scores: list[float], unanswerable_scores: list[float], thresholds):
    """For each threshold: share of unanswerable questions correctly refused, and share of
    answerable questions wrongly refused (top reranker score below the threshold)."""
    rows = []
    for t in thresholds:
        tr = sum(s < t for s in unanswerable_scores) / max(len(unanswerable_scores), 1)
        fr = sum(s < t for s in answerable_scores) / max(len(answerable_scores), 1)
        rows.append({"threshold": t, "unanswerable_refused": tr, "answerable_refused": fr})
    return rows


# ---------------------------------------------------------------- LLM judge
class JudgeResult(BaseModel):
    correctness: float = Field(
        description="1 if the answer gives the same key facts as the reference, 0.5 if partly, 0 if wrong or missing."
    )
    faithfulness: float = Field(
        description="Share (0 to 1) of the answer's factual claims that are supported by the passages."
    )
    reason: str = Field(description="One short sentence explaining the scores.")


JUDGE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You grade answers from a question-answering system about WHO guidelines. "
            "Be strict and objective. Judge correctness only against the reference answer, "
            "and faithfulness only against the passages the system was given.",
        ),
        (
            "human",
            "Question: {question}\n\nReference answer: {reference}\n\nSystem answer: {answer}\n\n"
            "Passages given to the system:\n{passages}",
        ),
    ]
)


class GeminiJudge:
    def __init__(self, api_key: str, model: str):
        from langchain_google_genai import ChatGoogleGenerativeAI

        llm = ChatGoogleGenerativeAI(
            model=model, google_api_key=api_key, temperature=0, max_retries=6
        )
        self.chain = JUDGE_PROMPT | llm.with_structured_output(JudgeResult)

    def judge(self, question: str, reference: str, answer: str, passages: str) -> JudgeResult:
        res = self.chain.invoke(
            {"question": question, "reference": reference, "answer": answer, "passages": passages}
        )
        return res or JudgeResult(correctness=0, faithfulness=0, reason="judge returned nothing")


def summarize_answers(rows: list[dict]) -> dict:
    ans = [r for r in rows if r["answerable"]]
    una = [r for r in rows if not r["answerable"]]
    cited = [r for r in ans if r["found"]]
    return {
        "answerable_n": len(ans),
        "unanswerable_n": len(una),
        "correctness": mean(r["correctness"] for r in ans) if ans else None,
        "faithfulness": mean(r["faithfulness"] for r in cited) if cited else None,
        "answered_rate": len(cited) / len(ans) if ans else None,
        "citation_page_accuracy": mean(r["citation_hit"] for r in cited) if cited else None,
        "verified_quote_rate": mean(r["verified_rate"] for r in cited) if cited else None,
        "refusal_accuracy": mean(0 if r["found"] else 1 for r in una) if una else None,
        "llm_calls_saved_by_guardrail": sum(r["abstained_before_llm"] for r in rows),
        "avg_latency_s": mean(r["latency_s"] for r in rows) if rows else None,
    }
