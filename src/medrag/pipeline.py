"""The full question -> cited answer pipeline."""

from __future__ import annotations

import re
import time
from dataclasses import asdict, dataclass, field

from .generation import NOT_FOUND_EN, NOT_FOUND_FR, AnswerGenerator, format_context
from .retrieval import Retriever
from .stores import Hit
from .text import strip_accents

_FR_WORDS = frozenset(
    "le la les un une des du de est sont quel quelle quels quelles combien pourquoi comment "
    "pour avec dans sur contre selon chez quand faut doit doivent recommandé recommandée".split()
)
_EN_WORDS = frozenset(
    "the a an is are what which how many much why when for with in on of should does do".split()
)


def looks_french(text: str) -> bool:
    words = re.findall(r"[\w'-]+", text.lower())
    fr = sum(w in _FR_WORDS for w in words) + 2 * bool(re.search(r"[éèêàùçô]", text.lower()))
    en = sum(w in _EN_WORDS for w in words)
    return fr > en


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", strip_accents(s.lower())).strip()


def quote_in_passage(quote: str, passage: str) -> bool:
    """True if the quote really appears in the passage (ignoring case, accents, spacing).

    Long quotes are accepted if most of their words appear in order-insensitive form,
    because models sometimes fix a hyphen or drop a word."""
    q, p = _norm(quote).strip(" .\"'"), _norm(passage)
    if not q:
        return False
    if q in p:
        return True
    words = [w for w in re.findall(r"\w+", q) if len(w) > 2]
    if len(words) < 4:
        return False
    present = sum(1 for w in words if w in p)
    return present / len(words) >= 0.8


@dataclass
class CitationOut:
    doc_id: str
    title: str
    page: int
    quote: str
    verified: bool


@dataclass
class RAGResponse:
    question: str
    answer: str
    found: bool
    citations: list[CitationOut] = field(default_factory=list)
    contexts: list[dict] = field(default_factory=list)
    retriever: str = ""
    abstained_before_llm: bool = False
    latency_s: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


class RAGPipeline:
    def __init__(
        self,
        retriever: Retriever,
        generator: AnswerGenerator,
        titles: dict[str, str] | None = None,
        top_n: int = 5,
        min_score: float | None = None,
        callbacks: list | None = None,
    ):
        self.retriever = retriever
        self.generator = generator
        self.titles = titles or {}
        self.top_n = top_n
        # only meaningful when the retriever returns reranker probabilities (0..1)
        self.min_score = min_score
        self.callbacks = callbacks or []

    def _not_found(self, question: str) -> str:
        return NOT_FOUND_FR if looks_french(question) else NOT_FOUND_EN

    def answer(self, question: str) -> RAGResponse:
        t0 = time.perf_counter()
        hits: list[Hit] = self.retriever.retrieve(question, self.top_n)
        contexts = [
            {
                "n": i,
                "doc_id": h.chunk.doc_id,
                "page": h.chunk.page,
                "score": h.score,
                "text": h.chunk.text,
            }
            for i, h in enumerate(hits, start=1)
        ]

        # Guardrail 1: if even the best passage is a poor match, say so without calling the LLM.
        if not hits or (self.min_score is not None and hits[0].score < self.min_score):
            return RAGResponse(
                question,
                self._not_found(question),
                False,
                [],
                contexts,
                self.retriever.name,
                True,
                time.perf_counter() - t0,
            )

        context = format_context(
            [
                (c["n"], c["text"], self.titles.get(c["doc_id"], c["doc_id"]), c["page"])
                for c in contexts
            ]
        )
        out = self.generator.generate(question, context, callbacks=self.callbacks)

        # Guardrail 2: keep only citations that point to a real passage, and check the quote.
        cites: list[CitationOut] = []
        seen = set()
        for c in out.citations:
            if not 1 <= c.source <= len(contexts):
                continue
            ctx = contexts[c.source - 1]
            key = (ctx["doc_id"], ctx["page"], c.quote)
            if key in seen:
                continue
            seen.add(key)
            cites.append(
                CitationOut(
                    doc_id=ctx["doc_id"],
                    title=self.titles.get(ctx["doc_id"], ctx["doc_id"]),
                    page=ctx["page"],
                    quote=c.quote,
                    verified=quote_in_passage(c.quote, ctx["text"]),
                )
            )

        found = bool(out.found_in_documents and cites)
        answer = out.answer if found else self._not_found(question)
        return RAGResponse(
            question,
            answer,
            found,
            cites if found else [],
            contexts,
            self.retriever.name,
            False,
            time.perf_counter() - t0,
        )
