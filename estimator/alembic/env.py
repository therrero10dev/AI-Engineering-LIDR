"""Alembic migration environment.

Runs on an async engine (asyncpg); a sync ``postgresql+psycopg://`` URL is
converted automatically.

The DB URL comes from the ``DATABASE_URL`` environment variable (falling back to
``app.config.Settings.DATABASE_URL``, which also reads ``.env``), never from
alembic.ini, so the container, the dev host and CI share one source of truth.
Migrations are discovered by importing ``app.persistence.models``: every
SQLAlchemy model in that module is registered against ``Base.metadata`` and
becomes visible to Alembic's autogenerate.

pgvector: the ``vector`` type is registered on the dialect so reflection (and
therefore ``alembic check`` / autogenerate) recognises ``vector`` columns
instead of warning about an unknown type and emitting inconsistent migrations.
"""
from __future__ import annotations

import asyncio
import os
from logging.config import fileConfig

import pgvector.sqlalchemy
from alembic import context
from sqlalchemy import pool
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import async_engine_from_config

from app.config import get_settings
from app.persistence.models import Base  # noqa: F401 — ensure models are imported

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)


def _async_url(url: str) -> str:
    """Swap the sync driver for asyncpg: the app keeps a sync ``DATABASE_URL``."""
    for sync_driver in ("postgresql+psycopg://", "postgresql://"):
        if url.startswith(sync_driver):
            return url.replace(sync_driver, "postgresql+asyncpg://", 1)
    return url


database_url = _async_url(os.environ.get("DATABASE_URL") or get_settings().DATABASE_URL)
# "%" must be doubled because the config parser treats it as interpolation.
config.set_main_option("sqlalchemy.url", database_url.replace("%", "%%"))

target_metadata = Base.metadata


def run_migrations_offline() -> None:
    """Generate SQL without a live connection — used by ``alembic upgrade --sql``."""
    context.configure(
        url=config.get_main_option("sqlalchemy.url"),
        target_metadata=target_metadata,
        literal_binds=True,
        compare_type=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()


def do_run_migrations(connection: Connection) -> None:
    # Teach reflection about pgvector's ``vector`` type (unknown to SQLAlchemy).
    connection.dialect.ischema_names["vector"] = pgvector.sqlalchemy.Vector
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        compare_type=True,
    )
    with context.begin_transaction():
        context.run_migrations()


async def run_async_migrations() -> None:
    """Open an async connection and run the sync migration code inside it."""
    connectable = async_engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )
    async with connectable.connect() as connection:
        await connection.run_sync(do_run_migrations)
    await connectable.dispose()


def run_migrations_online() -> None:
    """Apply migrations against a live database connection."""
    asyncio.run(run_async_migrations())


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
