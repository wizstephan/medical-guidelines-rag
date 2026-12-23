"""Step 2: read the PDFs, cut them into chunks, embed them with bge-m3 and store them in Qdrant."""

from __future__ import annotations

import logging
import time

from medrag.components import build_index
from medrag.config import get_settings
from medrag.embeddings import BgeM3Embedder


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    s = get_settings()
    t0 = time.time()
    embedder = BgeM3Embedder(s.embedding_model, s.device)
    n = build_index(s, embedder)
    print(f"Indexed {n} chunks in {time.time() - t0:.0f}s -> {s.index_dir}")


if __name__ == "__main__":
    main()
