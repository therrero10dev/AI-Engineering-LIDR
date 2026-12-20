#!/usr/bin/env -S uv run --project . python
"""Embed two texts and print their cosine similarity.

Usage::

    uv run python scripts/compare.py "first text" "second text"
    # or directly (uv picks the project venv):
    ./scripts/compare.py "first text" "second text"

Uses ``OpenAIEmbedder`` (text-embedding-3-small). Needs ``OPENAI_API_KEY`` in
the environment or in ``estimator/.env``.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Make ``app`` importable when this script runs directly from ``scripts/``.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import get_settings  # noqa: E402
from app.embedding_pipeline.embedder import OpenAIEmbedder  # noqa: E402


def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


def main() -> int:
    parser = argparse.ArgumentParser(description="Cosine similarity between two embedded texts.")
    parser.add_argument("text_a", help="first text")
    parser.add_argument("text_b", help="second text")
    args = parser.parse_args()

    api_key = get_settings().OPENAI_API_KEY
    if not api_key:
        print("error: OPENAI_API_KEY not set", file=sys.stderr)
        return 1

    embedder = OpenAIEmbedder(api_key=api_key)
    vec_a = embedder.embed_one(args.text_a)
    vec_b = embedder.embed_one(args.text_b)
    print(f"Text A: {args.text_a}")
    print(f"Text B: {args.text_b}")
    print(f"Cosine Similarity: {cosine_similarity(vec_a, vec_b):.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
