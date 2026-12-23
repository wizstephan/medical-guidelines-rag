from conftest import FakeGenerator

from medrag.generation import NOT_FOUND_EN, NOT_FOUND_FR
from medrag.pipeline import RAGPipeline, looks_french, quote_in_passage
from medrag.retrieval import BM25Retriever, DenseRetriever, HybridRetriever, RerankRetriever


def make(dense_index, embedder, bm25_index, reranker, gen, min_score=None):
    hybrid = HybridRetriever(DenseRetriever(embedder, dense_index), BM25Retriever(bm25_index), 5, 5)
    return RAGPipeline(
        RerankRetriever(hybrid, reranker, 5), gen, {"hyp": "Hypertension"}, 3, min_score
    )


def test_answer_has_verified_citation(
    dense_index, embedder, bm25_index, fake_reranker, fake_generator
):
    res = make(dense_index, embedder, bm25_index, fake_reranker, fake_generator).answer(
        "What systolic blood pressure starts drug treatment?"
    )
    assert res.found
    assert res.citations[0].doc_id == "hyp"
    assert res.citations[0].title == "Hypertension"
    assert res.citations[0].verified


def test_guardrail_skips_llm_when_nothing_matches(dense_index, embedder, bm25_index, fake_reranker):
    gen = FakeGenerator()
    res = make(dense_index, embedder, bm25_index, fake_reranker, gen, min_score=0.5).answer(
        "Quel est le meilleur traitement contre le paludisme grave ?"
    )
    assert not res.found and res.abstained_before_llm
    assert res.answer == NOT_FOUND_FR
    assert gen.calls == 0


def test_invalid_citation_means_not_found(dense_index, embedder, bm25_index, fake_reranker):
    gen = FakeGenerator(source=99)  # points to a passage that does not exist
    res = make(dense_index, embedder, bm25_index, fake_reranker, gen).answer(
        "target blood pressure"
    )
    assert not res.found and res.answer == NOT_FOUND_EN


def test_model_says_not_found(dense_index, embedder, bm25_index, fake_reranker):
    gen = FakeGenerator(found=False)
    res = make(dense_index, embedder, bm25_index, fake_reranker, gen).answer(
        "target blood pressure"
    )
    assert not res.found and res.citations == []


def test_quote_check():
    p = "WHO recommends a target blood pressure of less than 140/90 mmHg in all patients."
    assert quote_in_passage("target blood pressure of less than 140/90 mmHg", p)
    assert quote_in_passage("Target  blood-pressure of less than 140/90", p.replace("-", " "))
    assert not quote_in_passage("a target of 130/80 mmHg for everyone", p)


def test_language_detection():
    assert looks_french("Quelle est la durée recommandée pour les adultes ?")
    assert not looks_french("What is the recommended duration for adults?")
