"""Retrievers: dense only, BM25 only, hybrid (both, fused with RRF) and hybrid + reranker.

Each retriever has the same small interface, `retrieve(question, k) -> list[Hit]`,
so the evaluation script can compare them one against another.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from .embeddings import Embedder
from .stores import BM25Index, DenseIndex, Hit


class Retriever(Protocol):
    name: str

    def retrieve(self, question: str, k: int) -> list[Hit]: ...


class DenseRetriever:
    name = "dense"

    def __init__(self, embedder: Embedder, index: DenseIndex):
        self.embedder = embedder
        self.index = index

    def retrieve(self, question: str, k: int) -> list[Hit]:
        return self.index.search(self.embedder.embed_query(question), k)


class BM25Retriever:
    name = "bm25"

    def __init__(self, index: BM25Index):
        self.index = index

    def retrieve(self, question: str, k: int) -> list[Hit]:
        return self.index.search(question, k)


def reciprocal_rank_fusion(result_lists: list[list[Hit]], k: int = 60) -> list[Hit]:
    """Merge ranked lists: score(chunk) = sum over lists of 1 / (k + rank).

    RRF only uses ranks, so it does not matter that BM25 scores and cosine
    similarities live on different scales.
    """
    scores: dict[str, float] = {}
    first_seen: dict[str, Hit] = {}
    for hits in result_lists:
        for rank, hit in enumerate(hits, start=1):
            cid = hit.chunk.chunk_id
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
            first_seen.setdefault(cid, hit)
    ordered = sorted(scores, key=lambda c: scores[c], reverse=True)
    return [Hit(first_seen[c].chunk, scores[c], "hybrid") for c in ordered]


class HybridRetriever:
    name = "hybrid"

    def __init__(self, dense: DenseRetriever, bm25: BM25Retriever, dense_k=20, bm25_k=20, rrf_k=60):
        self.dense, self.bm25 = dense, bm25
        self.dense_k, self.bm25_k, self.rrf_k = dense_k, bm25_k, rrf_k

    def retrieve(self, question: str, k: int) -> list[Hit]:
        fused = reciprocal_rank_fusion(
            [
                self.dense.retrieve(question, self.dense_k),
                self.bm25.retrieve(question, self.bm25_k),
            ],
            k=self.rrf_k,
        )
        return fused[:k]


class Reranker(Protocol):
    def score(self, question: str, passages: list[str]) -> list[float]: ...


class CrossEncoderReranker:
    """BAAI/bge-reranker-v2-m3: reads question and passage together and scores the pair.

    Slower than vector search, so it only re-sorts the ~20 candidates the hybrid
    search already found. Scores are passed through a sigmoid, so they are in 0..1.
    """

    def __init__(self, model_name: str = "BAAI/bge-reranker-v2-m3", device: str = "cpu"):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name, device=device, max_length=512)

    def score(self, question: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        raw = np.asarray(
            self.model.predict([(question, p) for p in passages], batch_size=16), dtype=float
        )
        # one-label rerankers usually already return probabilities; make sure we are in 0..1
        if raw.min() < 0 or raw.max() > 1:
            raw = 1.0 / (1.0 + np.exp(-raw))
        return raw.tolist()


class RerankRetriever:
    name = "hybrid+rerank"

    def __init__(
        self, base: Retriever, reranker: Reranker, candidates: int = 20, cache_size: int = 256
    ):
        self.base = base
        self.reranker = reranker
        self.candidates = candidates
        # The cross-encoder is the slow part, so remember recent questions.
        self._cache: dict[str, list[Hit]] = {}
        self._cache_size = cache_size

    def retrieve(self, question: str, k: int) -> list[Hit]:
        ranked = self._cache.get(question)
        if ranked is None:
            cands = self.base.retrieve(question, self.candidates)
            scores = self.reranker.score(question, [h.chunk.text for h in cands])
            pairs = sorted(zip(cands, scores, strict=True), key=lambda x: x[1], reverse=True)
            ranked = [Hit(h.chunk, s, "rerank") for h, s in pairs]
            if len(self._cache) >= self._cache_size:
                self._cache.pop(next(iter(self._cache)))
            self._cache[question] = ranked
        return ranked[:k]
