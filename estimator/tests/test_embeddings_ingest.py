"""HTTP-level tests for POST /embeddings/ingest (no database, no OpenAI)."""

from __future__ import annotations

from contextlib import asynccontextmanager

import pytest

from app.dependencies import get_embedder
from app.embedding_pipeline.schemas import EmbeddedChunk
from app.main import app
from app.persistence.database import get_async_session
from app.persistence.models import Document

PAYLOAD = {
    "source_path": "budgets/BUD-1.json",
    "document_type": "budget",
    "content": {
        "budget_id": "BUD-1",
        "client_metadata": {"name": "Acme", "sector": "finance", "country": "ES"},
        "project_summary": "Banking API",
        "main_technology": "python",
        "year": 2024,
        "total_estimated_hours": 30,
        "components": [
            {
                "component_id": component_id,
                "name": component_id,
                "description": "Something",
                "tech_stack": ["python"],
                "estimated_hours": hours,
                "complexity": "low",
            }
            for component_id, hours in (("A", 10), ("B", 20))
        ],
    },
}


class FakeSession:
    def __init__(self, existing_id: int | None = None) -> None:
        self.existing_id = existing_id
        self.added: list = []
        self.committed = False
        self.rolled_back = False

    @asynccontextmanager
    async def begin(self):
        try:
            yield
        except Exception:
            self.rolled_back = True
            raise
        self.committed = True

    async def execute(self, _statement):
        return None

    async def scalar(self, _statement):
        return self.existing_id

    def add(self, row):
        self.added.append(row)

    def add_all(self, rows):
        self.added.extend(rows)

    async def flush(self):
        self.added[0].id = 7


class FakeEmbedder:
    def __init__(self, *, fails: bool = False) -> None:
        self.fails = fails
        self.calls = 0

    def embed_many(self, chunks):
        self.calls += 1
        if self.fails:
            raise RuntimeError("boom")
        return [EmbeddedChunk(**c.model_dump(), embedding=[0.1] * 1536) for c in chunks]


@pytest.fixture
def post(client):
    def _post(session: FakeSession, embedder: FakeEmbedder):
        app.dependency_overrides[get_async_session] = lambda: session
        app.dependency_overrides[get_embedder] = lambda: embedder
        return client.post("/embeddings/ingest", json=PAYLOAD)

    yield _post
    app.dependency_overrides.clear()


def test_ingest_stores_document_and_chunks(post):
    session, embedder = FakeSession(), FakeEmbedder()

    response = post(session, embedder)

    assert response.status_code == 200
    body = response.json()
    assert body.pop("ingestion_time_ms") >= 0
    assert body == {"document_id": 7, "chunks_created": 2, "embedding_dimension": 1536}
    assert isinstance(session.added[0], Document)
    assert [row.document_id for row in session.added[1:]] == [7, 7]
    assert session.committed
    assert embedder.calls == 1


def test_duplicate_source_path_returns_409(post):
    session, embedder = FakeSession(existing_id=3), FakeEmbedder()

    response = post(session, embedder)

    assert response.status_code == 409
    assert response.json() == {"detail": "Document already ingested", "document_id": 3}
    assert session.added == []
    assert embedder.calls == 0


def test_embedding_failure_rolls_back(post):
    session = FakeSession()

    response = post(session, FakeEmbedder(fails=True))

    assert response.status_code == 500
    assert session.rolled_back
    assert not session.committed
