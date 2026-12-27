"""POST /search — the k stored chunks nearest to a free-text query.

Status codes: 200 on success (``results`` is empty when nothing is stored), 422 on
invalid payload (FastAPI), 500 when the embeddings or database step fails.
"""

from __future__ import annotations

import asyncio
import time

import structlog
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.dependencies import get_embedder
from app.embedding_pipeline.embedder import OpenAIEmbedder
from app.embedding_pipeline.schemas import SearchRequest, SearchResponse, SearchResult
from app.persistence.database import get_async_session
from app.persistence.models import Chunk

log = structlog.get_logger()

router = APIRouter(tags=["search"])


@router.post("/search", response_model=SearchResponse)
async def search_chunks(
    request: SearchRequest,
    session: AsyncSession = Depends(get_async_session),
    embedder: OpenAIEmbedder = Depends(get_embedder),
) -> SearchResponse:
    started_at = time.perf_counter()

    try:
        # Same embedder as the ingest, so query and chunks share one vector space.
        # The OpenAI client is blocking: keep it off the event loop.
        query_embedding = await asyncio.to_thread(embedder.embed_one, request.query)
    except Exception as exc:  # noqa: BLE001
        log.error("search_embedding_failed", error_type=type(exc).__name__, error=str(exc)[:400])
        raise HTTPException(status_code=500, detail="Failed to generate embeddings") from exc

    distance = Chunk.embedding.cosine_distance(query_embedding).label("distance")
    statement = (
        select(
            Chunk.id,
            Chunk.document_id,
            Chunk.chunk_type,
            Chunk.content,
            Chunk.metadata_,
            distance,
        )
        .where(Chunk.embedding.is_not(None))
        .order_by(distance)
        .limit(request.k)
    )
    rows = (await session.execute(statement)).all()

    return SearchResponse(
        query=request.query,
        k=request.k,
        search_time_ms=int((time.perf_counter() - started_at) * 1000),
        results=[
            SearchResult(
                chunk_id=row.id,
                document_id=row.document_id,
                chunk_type=row.chunk_type,
                content=row.content,
                distance=row.distance,
                metadata=row.metadata_,
            )
            for row in rows
        ],
    )
