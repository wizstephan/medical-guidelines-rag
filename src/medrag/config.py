"""All settings in one place. Values come from environment variables or a .env file."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- LLM (answers + LLM judge) ---
    gemini_api_key: str = ""
    gemini_model: str = "gemini-flash-latest"
    llm_temperature: float = 0.0

    # --- storage ---
    data_dir: Path = ROOT / "data"
    documents_config: Path = ROOT / "configs" / "documents.yaml"
    qdrant_url: str = ""  # empty -> embedded Qdrant stored under data_dir
    collection: str = "who_guidelines"

    # --- models ---
    embedding_model: str = "BAAI/bge-m3"
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    device: str = "cpu"

    # --- chunking ---
    chunk_size: int = 1200  # characters
    chunk_overlap: int = 200

    # --- retrieval ---
    dense_k: int = 20
    bm25_k: int = 20
    rrf_k: int = 60
    rerank_top_n: int = 5
    # Reranker scores below this are treated as "the documents don't cover it".
    # Chosen from the evaluation (eval/results/results.md): answerable >= 0.73, off-topic <= 0.044.
    min_rerank_score: float = 0.2

    # --- tracing (optional) ---
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "https://cloud.langfuse.com"

    @property
    def pdf_dir(self) -> Path:
        return self.data_dir / "pdfs"

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "index"


@lru_cache
def get_settings() -> Settings:
    return Settings()
