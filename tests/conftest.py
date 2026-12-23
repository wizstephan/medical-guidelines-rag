from __future__ import annotations

import pytest

from medrag.chunking import chunk_pages
from medrag.documents import Page
from medrag.embeddings import HashingEmbedder
from medrag.generation import Citation, LLMAnswer
from medrag.stores import BM25Index, DenseIndex

PAGES = [
    Page(
        "hyp",
        12,
        "WHO recommends starting antihypertensive drug treatment in individuals with "
        "a confirmed diagnosis of hypertension and systolic blood pressure of 140 mmHg or higher "
        "or diastolic blood pressure of 90 mmHg or higher.",
    ),
    Page(
        "hyp",
        15,
        "WHO recommends a target blood pressure of less than 140/90 mmHg in all patients "
        "with hypertension without comorbidities.",
    ),
    Page(
        "pa",
        3,
        "Adults should do at least 150 to 300 minutes of moderate-intensity aerobic "
        "physical activity throughout the week.",
    ),
    Page(
        "pafr",
        2,
        "Les enfants et les adolescents devraient pratiquer en moyenne 60 minutes par "
        "jour d'activité physique d'intensité modérée à soutenue.",
    ),
]


@pytest.fixture
def chunks():
    return chunk_pages(PAGES, chunk_size=400, overlap=50)


@pytest.fixture
def embedder():
    return HashingEmbedder(dim=512)


@pytest.fixture
def dense_index(chunks, embedder):
    idx = DenseIndex.create(collection="test")
    idx.build(chunks, embedder.embed_documents([c.text for c in chunks]))
    return idx


@pytest.fixture
def bm25_index(chunks):
    return BM25Index(chunks)


class FakeGenerator:
    """Pretends to be Gemini: cites passage 1 with its first words."""

    def __init__(self, found: bool = True, source: int = 1):
        self.found, self.source = found, source
        self.calls = 0

    def generate(self, question, context, callbacks=None):
        self.calls += 1
        first = context.split("\n", 1)[1] if "\n" in context else context
        quote = " ".join(first.split()[:8])
        return LLMAnswer(
            found_in_documents=self.found,
            answer=f"Answer based on the passages [{self.source}].",
            citations=[Citation(source=self.source, quote=quote)],
        )


class FakeReranker:
    """Scores a passage by word overlap with the question (0..1)."""

    def score(self, question, passages):
        from medrag.text import tokenize

        q = set(tokenize(question))
        return [len(q & set(tokenize(p))) / max(len(q), 1) for p in passages]


@pytest.fixture
def fake_generator():
    return FakeGenerator()


@pytest.fixture
def fake_reranker():
    return FakeReranker()
