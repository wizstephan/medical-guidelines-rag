from medrag.evaluation import first_relevant_rank, retrieval_metrics
from medrag.retrieval import (
    BM25Retriever,
    DenseRetriever,
    HybridRetriever,
    RerankRetriever,
    reciprocal_rank_fusion,
)
from medrag.stores import Hit


def test_bm25_finds_keyword_match(bm25_index):
    hits = BM25Retriever(bm25_index).retrieve("systolic blood pressure 140 mmHg drug treatment", 3)
    assert hits[0].chunk.doc_id == "hyp" and hits[0].chunk.page == 12


def test_bm25_ignores_accents_and_stopwords(bm25_index):
    hits = BM25Retriever(bm25_index).retrieve("activite physique des enfants", 2)
    assert hits[0].chunk.doc_id == "pafr"


def test_dense_retriever_returns_k(dense_index, embedder):
    hits = DenseRetriever(embedder, dense_index).retrieve("aerobic physical activity adults", 2)
    assert len(hits) == 2
    assert hits[0].chunk.doc_id == "pa"


def test_rrf_rewards_items_in_both_lists(chunks):
    a, b, c = chunks[0], chunks[1], chunks[2]
    fused = reciprocal_rank_fusion(
        [[Hit(a, 1, "dense"), Hit(b, 1, "dense")], [Hit(b, 1, "bm25"), Hit(c, 1, "bm25")]]
    )
    assert fused[0].chunk.chunk_id == b.chunk_id


def test_hybrid_and_rerank(dense_index, embedder, bm25_index, fake_reranker):
    hybrid = HybridRetriever(DenseRetriever(embedder, dense_index), BM25Retriever(bm25_index), 5, 5)
    rr = RerankRetriever(hybrid, fake_reranker, candidates=5)
    hits = rr.retrieve("target blood pressure hypertension", 2)
    assert hits[0].chunk.page == 15
    assert hits[0].score >= hits[1].score


def test_metrics():
    m = retrieval_metrics([1, 3, None, 2])
    assert m["recall@1"] == 0.25
    assert m["recall@3"] == 0.75
    assert abs(m["mrr@10"] - (1 + 1 / 3 + 1 / 2) / 4) < 1e-9


def test_first_relevant_rank(chunks):
    hits = [Hit(c, 0, "x") for c in chunks]
    assert first_relevant_rank(hits, {("pa", 3)}) == 3
    assert first_relevant_rank(hits, {("pa", 99)}) is None
