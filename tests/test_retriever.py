"""Real Voyage embeddings + real Postgres search, wired together -- skips
without a live Voyage key.
"""

from __future__ import annotations

import pytest

from caribbean.chunker import Chunk
from caribbean.embeddings import embed_documents
from caribbean.retriever import retrieve
from caribbean.vectorstore import VectorStore
from tests._env import HAS_VOYAGE_KEY

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.skipif(
        not HAS_VOYAGE_KEY,
        reason="No CARIBBEAN_VOYAGE_API_KEY configured -- skipping real Voyage calls",
    ),
]


async def test_retrieve_finds_relevant_chunk_over_irrelevant(store: VectorStore):
    chunks = [
        Chunk(text="Quarterly revenue increased 12% year over year.", page=1, index=0, source_file="q3.txt"),
        Chunk(text="The office cafeteria menu changed on Tuesday.", page=1, index=1, source_file="notes.txt"),
    ]
    embeddings = embed_documents([c.text for c in chunks])
    await store.add_chunks("doc-1", chunks, embeddings)

    results = await retrieve("What was the revenue growth?", store, top_k=5, min_similarity=0.0)

    assert results
    assert results[0].source_file == "q3.txt"
