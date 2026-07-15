"""Real Postgres+pgvector tests -- no mocked database. Embedding VALUES are
hand-constructed unit vectors (deterministic test data, not a mock of
Voyage): what's under test here is pgvector's cosine-distance ordering and
our min_similarity filtering, not where the embedding came from.
"""

from __future__ import annotations

import math

import pytest

from caribbean.chunker import Chunk
from caribbean.config import settings
from caribbean.vectorstore import VectorStore

pytestmark = pytest.mark.asyncio


def _unit_vector(active_dims: dict[int, float]) -> list[float]:
    v = [0.0] * settings.embedding_dim
    for i, val in active_dims.items():
        v[i] = val
    norm = math.sqrt(sum(x * x for x in v))
    return [x / norm for x in v]


def _chunk(text: str, index: int) -> Chunk:
    return Chunk(text=text, page=1, index=index, source_file="doc.txt")


async def test_search_empty_store_returns_empty(store: VectorStore):
    query = _unit_vector({0: 1.0})
    assert await store.search(query) == []


async def test_add_chunks_empty_list_returns_zero(store: VectorStore):
    assert await store.add_chunks("doc-1", [], []) == 0


async def test_add_chunks_mismatched_lengths_raises(store: VectorStore):
    with pytest.raises(ValueError, match="mismatch"):
        await store.add_chunks("doc-1", [_chunk("a", 0)], [])


async def test_add_and_search_orders_by_similarity(store: VectorStore):
    # Query points along dim 0. Chunk A is identical (similarity 1.0),
    # chunk B is a 45-degree rotation toward dim 1 (similarity ~0.707),
    # chunk C is orthogonal (similarity 0.0).
    query = _unit_vector({0: 1.0})
    chunk_a = _chunk("exact match", 0)
    chunk_b = _chunk("partial match", 1)
    chunk_c = _chunk("orthogonal", 2)

    await store.add_chunks(
        "doc-1",
        [chunk_c, chunk_a, chunk_b],  # insert out of similarity order on purpose
        [
            _unit_vector({1: 1.0}),
            _unit_vector({0: 1.0}),
            _unit_vector({0: 1.0, 1: 1.0}),
        ],
    )

    results = await store.search(query, top_k=10, min_similarity=-1.0)

    assert [r.text for r in results] == ["exact match", "partial match", "orthogonal"]
    assert results[0].similarity == pytest.approx(1.0, abs=1e-4)
    assert results[1].similarity == pytest.approx(0.7071, abs=1e-3)
    assert results[2].similarity == pytest.approx(0.0, abs=1e-4)


async def test_min_similarity_filters_low_matches(store: VectorStore):
    query = _unit_vector({0: 1.0})
    await store.add_chunks(
        "doc-1",
        [_chunk("close", 0), _chunk("far", 1)],
        [_unit_vector({0: 1.0}), _unit_vector({1: 1.0})],  # similarity 1.0 and 0.0
    )

    results = await store.search(query, top_k=10, min_similarity=0.5)

    assert len(results) == 1
    assert results[0].text == "close"


async def test_top_k_limits_result_count(store: VectorStore):
    query = _unit_vector({0: 1.0})
    chunks = [_chunk(f"chunk-{i}", i) for i in range(5)]
    embeddings = [_unit_vector({0: 1.0}) for _ in range(5)]  # all identical similarity
    await store.add_chunks("doc-1", chunks, embeddings)

    results = await store.search(query, top_k=2, min_similarity=-1.0)

    assert len(results) == 2


async def test_citations_carry_correct_page_and_source(store: VectorStore):
    query = _unit_vector({0: 1.0})
    chunk = Chunk(text="found me", page=7, index=3, source_file="report.pdf")
    await store.add_chunks("doc-1", [chunk], [_unit_vector({0: 1.0})])

    results = await store.search(query, top_k=1, min_similarity=-1.0)

    assert results[0].page == 7
    assert results[0].source_file == "report.pdf"
    assert results[0].chunk_index == 3
