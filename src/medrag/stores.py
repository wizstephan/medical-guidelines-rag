"""The two indexes: a Qdrant vector collection (meaning) and a BM25 index (keywords)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from .chunking import Chunk
from .text import tokenize


@dataclass
class Hit:
    chunk: Chunk
    score: float
    source: str  # "dense", "bm25", "hybrid" or "rerank"


class DenseIndex:
    """Qdrant collection with one point per chunk (cosine similarity)."""

    def __init__(self, client, collection: str):
        self.client = client
        self.collection = collection

    @classmethod
    def create(cls, url: str = "", path: Path | None = None, collection: str = "who_guidelines"):
        from qdrant_client import QdrantClient

        if url:
            client = QdrantClient(url=url)
        elif path is not None:
            path.mkdir(parents=True, exist_ok=True)
            client = QdrantClient(path=str(path))
        else:
            client = QdrantClient(":memory:")
        return cls(client, collection)

    def build(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        from qdrant_client import models

        if self.client.collection_exists(self.collection):
            self.client.delete_collection(self.collection)
        self.client.create_collection(
            self.collection,
            vectors_config=models.VectorParams(
                size=vectors.shape[1], distance=models.Distance.COSINE
            ),
        )
        batch = 256
        for start in range(0, len(chunks), batch):
            self.client.upsert(
                self.collection,
                points=[
                    models.PointStruct(
                        id=start + i, vector=vectors[start + i].tolist(), payload=c.to_dict()
                    )
                    for i, c in enumerate(chunks[start : start + batch])
                ],
            )

    def search(self, query_vector: np.ndarray, k: int) -> list[Hit]:
        res = self.client.query_points(
            self.collection, query=query_vector.tolist(), limit=k, with_payload=True
        ).points
        return [Hit(Chunk(**p.payload), float(p.score), "dense") for p in res]


class BM25Index:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenize(c.text) or ["_empty_"] for c in chunks])

    def search(self, query: str, k: int) -> list[Hit]:
        q = tokenize(query)
        if not q:
            return []
        scores = self.bm25.get_scores(q)
        top = np.argsort(-scores)[:k]
        return [Hit(self.chunks[i], float(scores[i]), "bm25") for i in top if scores[i] > 0]


def save_chunks(chunks: list[Chunk], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")


def load_chunks(path: Path) -> list[Chunk]:
    with path.open(encoding="utf-8") as f:
        return [Chunk(**json.loads(line)) for line in f if line.strip()]
