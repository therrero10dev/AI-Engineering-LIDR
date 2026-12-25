"""SQLAlchemy engine, session factory and per-request session helpers.

The Session 6 ingestion paths use the *synchronous* SQLAlchemy 2.0 API: they run
as BackgroundTasks or one-shot admin operations. The Session 8 vector store
(``POST /embeddings/ingest``) uses the async API on asyncpg.
"""
from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from functools import lru_cache

from sqlalchemy import Engine, create_engine
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import Session, sessionmaker

from app.config import get_settings


@lru_cache
def create_engine_from_settings() -> Engine:
    """Build the global engine from ``Settings.DATABASE_URL`` (singleton)."""
    return create_engine(
        get_settings().DATABASE_URL,
        pool_pre_ping=True,
        future=True,
    )


SessionLocal = sessionmaker(
    bind=create_engine_from_settings(),
    autoflush=False,
    autocommit=False,
    expire_on_commit=False,
    future=True,
)


def get_session() -> Iterator[Session]:
    """FastAPI dependency that yields a Session and closes it on exit."""
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()


def to_async_url(url: str) -> str:
    """Swap the sync driver of ``DATABASE_URL`` for asyncpg."""
    for sync_driver in ("postgresql+psycopg://", "postgresql://"):
        if url.startswith(sync_driver):
            return url.replace(sync_driver, "postgresql+asyncpg://", 1)
    return url


@lru_cache
def get_async_sessionmaker() -> async_sessionmaker[AsyncSession]:
    """Build the async engine and session factory on first use (singleton)."""
    engine = create_async_engine(to_async_url(get_settings().DATABASE_URL), pool_pre_ping=True)
    return async_sessionmaker(engine, autoflush=False, expire_on_commit=False)


async def get_async_session() -> AsyncIterator[AsyncSession]:
    """FastAPI dependency that yields an AsyncSession and closes it on exit."""
    async with get_async_sessionmaker()() as session:
        yield session
