"""Shared fixtures. Tests run against the real Postgres+pgvector from
docker-compose.yml (`docker compose up -d postgres`, port 5433) -- no mocks.
Voyage- and Anthropic-dependent tests skip gracefully when no credentials
are configured rather than faking either API.
"""

from __future__ import annotations

import os

import pytest
import pytest_asyncio

os.environ.setdefault(
    "CARIBBEAN_DATABASE_URL", "postgresql://caribbean:caribbean@localhost:5433/caribbean"
)

from caribbean.vectorstore import VectorStore  # noqa: E402


@pytest_asyncio.fixture
async def store():
    vs = await VectorStore.connect()
    async with vs._pool.acquire() as conn:
        await conn.execute("TRUNCATE TABLE chunks RESTART IDENTITY")
    yield vs
    await vs.close()


@pytest.fixture
def has_voyage_key() -> bool:
    return bool(os.environ.get("CARIBBEAN_VOYAGE_API_KEY"))
