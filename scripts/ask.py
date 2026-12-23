"""Ask one question from the terminal.

python scripts/ask.py "Quelle est la durée d'activité physique recommandée pour les adultes ?"
"""

from __future__ import annotations

import argparse

from medrag.components import Components, load_real_models
from medrag.config import get_settings
from medrag.generation import GeminiGenerator
from medrag.tracing import langfuse_callbacks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--pipeline", choices=["naive", "improved"], default="improved")
    args = ap.parse_args()

    s = get_settings()
    embedder, reranker = load_real_models(s)
    comp = Components.load(s, embedder, reranker)
    gen = GeminiGenerator(s.gemini_api_key, s.gemini_model, s.llm_temperature)
    res = comp.pipeline(args.pipeline, gen, langfuse_callbacks(s)).answer(args.question)

    print("\n" + res.answer + "\n")
    for c in res.citations:
        mark = "✓" if c.verified else "?"
        print(f'  {mark} {c.title}, page {c.page}: "{c.quote}"')
    print(f"\n({res.retriever}, {res.latency_s:.1f}s)")


if __name__ == "__main__":
    main()
