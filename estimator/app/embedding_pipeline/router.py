"""POST /embeddings/ingest — budgets in, embedded chunks and stats out.

Status codes: 200 on success, 422 on invalid payload (FastAPI), 500 when the
embeddings step fails (generic message to the client, detail in the logs).
"""

from __future__ import annotations

import structlog
from fastapi import APIRouter, Depends, HTTPException

from app.dependencies import get_chunker, get_embedder
from app.embedding_pipeline.chunker import JSONStructuralChunker
from app.embedding_pipeline.embedder import OpenAIEmbedder, build_stats
from app.embedding_pipeline.schemas import IngestRequest, IngestResponse

log = structlog.get_logger()

router = APIRouter(tags=["embeddings"])


# Plain ``def`` on purpose: the OpenAI client and the retry waits are blocking, so
# FastAPI must run this handler in its threadpool, not on the event loop.
@router.post("/ingest", response_model=IngestResponse)
def ingest_budgets(
    request: IngestRequest,
    chunker: JSONStructuralChunker = Depends(get_chunker),
    embedder: OpenAIEmbedder = Depends(get_embedder),
) -> IngestResponse:
    chunks = chunker.chunk(request.budgets)

    try:
        embedded = embedder.embed_many(chunks)
    except Exception as exc:  # noqa: BLE001
        log.error(
            "embedding_ingest_failed",
            error_type=type(exc).__name__,
            error=str(exc)[:400],
            total_budgets=len(request.budgets),
            total_chunks=len(chunks),
        )
        raise HTTPException(status_code=500, detail="Failed to generate embeddings") from exc

    return IngestResponse(chunks=embedded, stats=build_stats(len(request.budgets), embedded))
