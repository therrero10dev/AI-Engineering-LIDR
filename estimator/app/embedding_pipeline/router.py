"""POST /embeddings/ingest — one budget in, one document and its embedded chunks stored.

Status codes: 200 on success, 409 if ``source_path`` is already ingested, 422 on
invalid payload (FastAPI), 500 when the embeddings or database step fails.
"""

from __future__ import annotations

import asyncio
import time

import structlog
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import JSONResponse
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.dependencies import get_chunker, get_embedder
from app.embedding_pipeline.chunker import JSONStructuralChunker
from app.embedding_pipeline.embedder import OpenAIEmbedder
from app.embedding_pipeline.schemas import (
    DuplicateDocumentResponse,
    IngestRequest,
    IngestResponse,
)
from app.persistence.database import get_async_session
from app.persistence.models import Chunk, Document

log = structlog.get_logger()

router = APIRouter(tags=["embeddings"])

CHUNK_TYPE = "budget_component"


@router.post(
    "/ingest",
    response_model=IngestResponse,
    responses={409: {"model": DuplicateDocumentResponse}},
)
async def ingest_budget(
    request: IngestRequest,
    session: AsyncSession = Depends(get_async_session),
    chunker: JSONStructuralChunker = Depends(get_chunker),
    embedder: OpenAIEmbedder = Depends(get_embedder),
) -> IngestResponse | JSONResponse:
    started_at = time.perf_counter()

    # One transaction: commits when the block exits, rolls back on any exception.
    async with session.begin():
        # Serializes concurrent ingests of the same source_path (it has no unique
        # constraint). Released automatically when the transaction ends.
        await session.execute(
            select(func.pg_advisory_xact_lock(func.hashtextextended(request.source_path, 0)))
        )
        existing_id = await session.scalar(
            select(Document.id).where(Document.source_path == request.source_path).limit(1)
        )
        if existing_id is not None:
            duplicate = DuplicateDocumentResponse(document_id=existing_id)
            return JSONResponse(status_code=409, content=duplicate.model_dump())

        document = Document(
            source_path=request.source_path, document_type=request.document_type
        )
        session.add(document)
        await session.flush()  # assigns document.id

        chunks = chunker.chunk([request.content])

        try:
            # The OpenAI client and the retry waits are blocking: keep them off the event loop.
            embedded = await asyncio.to_thread(embedder.embed_many, chunks)
        except Exception as exc:  # noqa: BLE001
            log.error(
                "embedding_ingest_failed",
                error_type=type(exc).__name__,
                error=str(exc)[:400],
                source_path=request.source_path,
                total_chunks=len(chunks),
            )
            raise HTTPException(status_code=500, detail="Failed to generate embeddings") from exc

        session.add_all(
            Chunk(
                document_id=document.id,
                chunk_type=CHUNK_TYPE,
                content=chunk.text,
                embedding=chunk.embedding,
                metadata_=chunk.metadata,
            )
            for chunk in embedded
        )

    return IngestResponse(
        document_id=document.id,
        chunks_created=len(embedded),
        embedding_dimension=len(embedded[0].embedding),
        ingestion_time_ms=int((time.perf_counter() - started_at) * 1000),
    )
