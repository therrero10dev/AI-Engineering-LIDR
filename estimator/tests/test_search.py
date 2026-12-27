"""HTTP-level tests for POST /search (no database, no OpenAI)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from sqlalchemy.dialects import postgresql

from app.dependencies import get_embedder
from app.main import app
from app.persistence.database import get_async_session

ROW = SimpleNamespace(
    id=11,
    document_id=7,
    chunk_type="budget_component",
    content="OAuth login",
    metadata_={"budget_id": "BUD-1", "tech_stack": ["python"]},
    distance=0.25,
)


class FakeSession:
    def __init__(self, rows: list) -> None:
        self.rows = rows
        self.statements: list = []

    async def execute(self, statement):
        self.statements.append(statement)
        return SimpleNamespace(all=lambda: self.rows)


class FakeEmbedder:
    def __init__(self, *, fails: bool = False) -> None:
        self.fails = fails
        self.queries: list[str] = []

    def embed_one(self, text):
        self.queries.append(text)
        if self.fails:
            raise RuntimeError("boom")
        return [0.1] * 1536


@pytest.fixture
def post(client):
    def _post(payload: dict, session: FakeSession, embedder: FakeEmbedder):
        app.dependency_overrides[get_async_session] = lambda: session
        app.dependency_overrides[get_embedder] = lambda: embedder
        return client.post("/search", json=payload)

    yield _post
    app.dependency_overrides.clear()


def test_search_returns_nearest_chunks(post):
    session, embedder = FakeSession([ROW]), FakeEmbedder()

    response = post({"query": "login", "k": 3}, session, embedder)

    assert response.status_code == 200
    body = response.json()
    assert body.pop("search_time_ms") >= 0
    assert body == {
        "query": "login",
        "k": 3,
        "results": [
            {
                "chunk_id": 11,
                "document_id": 7,
                "chunk_type": "budget_component",
                "content": "OAuth login",
                "distance": 0.25,
                "metadata": {"budget_id": "BUD-1", "tech_stack": ["python"]},
            }
        ],
    }
    assert embedder.queries == ["login"]
    compiled = session.statements[0].compile(dialect=postgresql.dialect())
    assert "<=>" in str(compiled)
    assert "ORDER BY distance" in str(compiled)
    assert 3 in compiled.params.values()


@pytest.mark.parametrize(
    "payload",
    [{"query": "  ", "k": 3}, {"query": "login", "k": 0}, {"query": "login", "k": 101}],
)
def test_search_rejects_invalid_payload(post, payload):
    embedder = FakeEmbedder()

    response = post(payload, FakeSession([]), embedder)

    assert response.status_code == 422
    assert embedder.queries == []


def test_search_embedding_failure_returns_500(post):
    session = FakeSession([])

    response = post({"query": "login", "k": 3}, session, FakeEmbedder(fails=True))

    assert response.status_code == 500
    assert session.statements == []
