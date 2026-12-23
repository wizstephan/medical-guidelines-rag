"""Wire the pieces together: build the indexes once, then load retrievers and pipelines."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

from .chunking import Chunk, chunk_pages
from .config import Settings
from .documents import load_specs, read_pdf_pages
from .embeddings import Embedder
from .pipeline import RAGPipeline
from .retrieval import (
    BM25Retriever,
    DenseRetriever,
    HybridRetriever,
    Reranker,
    RerankRetriever,
    Retriever,
)
from .stores import BM25Index, DenseIndex, load_chunks, save_chunks

log = logging.getLogger(__name__)

RETRIEVER_NAMES = ("dense", "bm25", "hybrid", "hybrid+rerank")


def chunks_path(settings: Settings) -> Path:
    return settings.index_dir / "chunks.jsonl"


def build_chunks(settings: Settings) -> list[Chunk]:
    chunks: list[Chunk] = []
    for spec in load_specs(settings.documents_config):
        pdf = settings.pdf_dir / f"{spec.id}.pdf"
        if not pdf.exists():
            raise FileNotFoundError(f"{pdf} is missing. Run: python scripts/download_docs.py")
        pages = read_pdf_pages(pdf, spec.id)
        doc_chunks = chunk_pages(pages, settings.chunk_size, settings.chunk_overlap)
        log.info("%s: %d pages -> %d chunks", spec.id, len(pages), len(doc_chunks))
        chunks.extend(doc_chunks)
    return chunks


def open_dense_index(settings: Settings) -> DenseIndex:
    return DenseIndex.create(
        url=settings.qdrant_url,
        path=None if settings.qdrant_url else settings.index_dir / "qdrant",
        collection=settings.collection,
    )


def build_index(settings: Settings, embedder: Embedder, chunks: list[Chunk] | None = None) -> int:
    chunks = chunks if chunks is not None else build_chunks(settings)
    save_chunks(chunks, chunks_path(settings))
    vectors = embedder.embed_documents([c.text for c in chunks])
    index = open_dense_index(settings)
    index.build(chunks, vectors)
    (settings.index_dir / "manifest.json").write_text(
        json.dumps(
            {
                "embedding_model": settings.embedding_model,
                "chunks": len(chunks),
                "chunk_size": settings.chunk_size,
                "chunk_overlap": settings.chunk_overlap,
            },
            indent=2,
        )
    )
    index.client.close()
    return len(chunks)


def titles(settings: Settings) -> dict[str, str]:
    return {s.id: s.title for s in load_specs(settings.documents_config)}


@dataclass
class Components:
    settings: Settings
    embedder: Embedder
    reranker: Reranker | None
    dense_index: DenseIndex
    bm25_index: BM25Index

    @classmethod
    def load(cls, settings: Settings, embedder: Embedder, reranker: Reranker | None) -> Components:
        chunks = load_chunks(chunks_path(settings))
        return cls(settings, embedder, reranker, open_dense_index(settings), BM25Index(chunks))

    def retriever(self, name: str) -> Retriever:
        if name == "hybrid+rerank" and getattr(self, "_rerank", None) is not None:
            return self._rerank
        s = self.settings
        dense = DenseRetriever(self.embedder, self.dense_index)
        bm25 = BM25Retriever(self.bm25_index)
        if name == "dense":
            return dense
        if name == "bm25":
            return bm25
        hybrid = HybridRetriever(dense, bm25, s.dense_k, s.bm25_k, s.rrf_k)
        if name == "hybrid":
            return hybrid
        if name == "hybrid+rerank":
            if self.reranker is None:
                raise ValueError("hybrid+rerank needs a reranker")
            self._rerank = RerankRetriever(
                hybrid, self.reranker, candidates=max(s.dense_k, s.bm25_k)
            )
            return self._rerank
        raise ValueError(f"unknown retriever {name!r}; choose from {RETRIEVER_NAMES}")

    def pipeline(self, kind: str, generator, callbacks: list | None = None) -> RAGPipeline:
        """kind = "naive" (dense top-5, no guardrail) or "improved" (hybrid + rerank + guardrail)."""
        if kind == "naive":
            return RAGPipeline(
                self.retriever("dense"), generator, titles(self.settings), 5, None, callbacks
            )
        if kind == "improved":
            return RAGPipeline(
                self.retriever("hybrid+rerank"),
                generator,
                titles(self.settings),
                self.settings.rerank_top_n,
                self.settings.min_rerank_score,
                callbacks,
            )
        raise ValueError("kind must be 'naive' or 'improved'")


def load_real_models(settings: Settings) -> tuple[Embedder, Reranker]:
    from .embeddings import BgeM3Embedder
    from .retrieval import CrossEncoderReranker

    return (
        BgeM3Embedder(settings.embedding_model, settings.device),
        CrossEncoderReranker(settings.reranker_model, settings.device),
    )
