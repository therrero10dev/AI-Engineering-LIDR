"""Embed chunks with the OpenAI embeddings API."""

from __future__ import annotations

import time

import structlog
from openai import OpenAI, RateLimitError

from app.embedding_pipeline.schemas import Chunk, EmbeddedChunk, IngestStats

log = structlog.get_logger()

# Default dimension (1536): the ``dimensions`` parameter is deliberately not sent.
EMBEDDING_MODEL = "text-embedding-3-small"

# PRICE, CHANGES OVER TIME: USD per 1M input tokens of text-embedding-3-small.
EMBEDDING_PRICE_USD_PER_MILLION_TOKENS = 0.02

BATCH_SIZE = 100

# Waits before each retry after a RateLimitError.
RETRY_DELAYS_SECONDS = (1, 2, 4)


def estimate_cost_usd(total_tokens: int) -> float:
    return round(total_tokens * EMBEDDING_PRICE_USD_PER_MILLION_TOKENS / 1_000_000, 8)


def build_stats(total_budgets: int, chunks: list[EmbeddedChunk]) -> IngestStats:
    """Build the ``stats`` block of ``IngestResponse``."""
    total_tokens = sum(chunk.token_count for chunk in chunks)
    return IngestStats(
        total_budgets=total_budgets,
        total_chunks=len(chunks),
        total_tokens=total_tokens,
        estimated_cost_usd=estimate_cost_usd(total_tokens),
    )


class OpenAIEmbedder:
    def __init__(self, client: OpenAI | None = None, *, api_key: str | None = None) -> None:
        client = client or OpenAI(api_key=api_key)
        # Disable the SDK's own retries so they do not stack on top of ours.
        self._client = client.with_options(max_retries=0)

    def embed_one(self, text: str) -> list[float]:
        vectors, _ = self._create_embeddings([text])
        return vectors[0]

    def embed_many(self, chunks: list[Chunk]) -> list[EmbeddedChunk]:
        """Embed ``chunks`` in batches of ``BATCH_SIZE``, preserving their order."""
        embedded: list[EmbeddedChunk] = []
        for start in range(0, len(chunks), BATCH_SIZE):
            batch = chunks[start : start + BATCH_SIZE]
            started_at = time.perf_counter()
            vectors, total_tokens = self._create_embeddings([chunk.text for chunk in batch])
            log.info(
                "embedding_batch_completed",
                model=EMBEDDING_MODEL,
                chunks=len(batch),
                input_tokens=total_tokens,
                cost_usd=estimate_cost_usd(total_tokens),
                latency_ms=int((time.perf_counter() - started_at) * 1000),
            )
            embedded.extend(
                EmbeddedChunk(**chunk.model_dump(), embedding=vector)
                for chunk, vector in zip(batch, vectors, strict=True)
            )
        return embedded

    def _create_embeddings(self, texts: list[str]) -> tuple[list[list[float]], int]:
        """One API call, retried on rate limits. Any other error propagates."""
        for attempt, delay in enumerate(RETRY_DELAYS_SECONDS, start=1):
            try:
                return self._request(texts)
            except RateLimitError:
                log.warning(
                    "embedding_rate_limited",
                    model=EMBEDDING_MODEL,
                    attempt=attempt,
                    retry_in_seconds=delay,
                )
                time.sleep(delay)
        # Last attempt after the final wait: a RateLimitError now reaches the caller.
        return self._request(texts)

    def _request(self, texts: list[str]) -> tuple[list[list[float]], int]:
        response = self._client.embeddings.create(model=EMBEDDING_MODEL, input=texts)
        ordered = sorted(response.data, key=lambda item: item.index)
        return [item.embedding for item in ordered], response.usage.total_tokens
