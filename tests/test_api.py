"""End-to-end: real HTTP requests against the FastAPI app, real Postgres,
real Voyage (skips without a key), real Claude. This is the actual
deployed surface under test, not a unit-level shortcut.
"""

from __future__ import annotations

from contextlib import asynccontextmanager

import pytest
from httpx import ASGITransport, AsyncClient

from caribbean.api import app
from caribbean.config import settings
from tests._env import HAS_ANTHROPIC_CREDENTIAL, HAS_VOYAGE_KEY

pytestmark = pytest.mark.asyncio


@pytest.fixture(autouse=True)
def _configure_test_api_key(monkeypatch):
    monkeypatch.setattr(settings, "api_keys", "test-key")
    yield


@asynccontextmanager
async def _client():
    # httpx's ASGITransport does not run the app's lifespan on its own --
    # without this, app.state.store is never set and every non-trivial
    # endpoint 500s with AttributeError. Real uvicorn always runs lifespan
    # on startup; this is purely a test-harness gap, not a production one.
    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            yield client


async def test_health_requires_no_auth():
    async with _client() as client:
        resp = await client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


async def test_ingest_rejects_wrong_api_key():
    async with _client() as client:
        resp = await client.post(
            "/ingest",
            headers={"x-api-key": "wrong-key"},
            files={"file": ("notes.txt", b"hello world", "text/plain")},
        )
    assert resp.status_code == 401


async def test_ingest_rejects_unsupported_file_type():
    async with _client() as client:
        resp = await client.post(
            "/ingest",
            headers={"x-api-key": "test-key"},
            files={"file": ("data.csv", b"a,b,c\n1,2,3\n", "text/csv")},
        )
    assert resp.status_code == 400


@pytest.mark.skipif(
    not (HAS_VOYAGE_KEY and HAS_ANTHROPIC_CREDENTIAL),
    reason="Needs both a Voyage key and an Anthropic credential -- skipping real ingest+query pipeline",
)
async def test_ingest_then_query_full_pipeline():
    content = b"The launch date for Project Meridian is scheduled for March 3rd, 2027."

    async with _client() as client:
        ingest_resp = await client.post(
            "/ingest",
            headers={"x-api-key": "test-key"},
            files={"file": ("meridian.txt", content, "text/plain")},
        )
        assert ingest_resp.status_code == 200
        assert ingest_resp.json()["chunks_ingested"] >= 1

        query_resp = await client.post(
            "/query",
            headers={"x-api-key": "test-key"},
            json={"question": "When is Project Meridian launching?"},
        )

    assert query_resp.status_code == 200
    body = query_resp.json()
    assert "march" in body["answer"].lower() or "2027" in body["answer"]
    assert body["source_count"] >= 1
    assert any(c["source_file"] == "meridian.txt" for c in body["citations"])
