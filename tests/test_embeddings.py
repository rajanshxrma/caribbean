"""Real Voyage AI calls -- skips without a live key rather than mocking the
embedding API. Run these once CARIBBEAN_VOYAGE_API_KEY is set (after
Rajan signs up for Voyage and provisions a key).
"""

from __future__ import annotations

import pytest

from caribbean.config import settings
from caribbean.embeddings import embed_documents, embed_query
from tests._env import HAS_VOYAGE_KEY

pytestmark = pytest.mark.skipif(
    not HAS_VOYAGE_KEY,
    reason="No CARIBBEAN_VOYAGE_API_KEY configured -- skipping real Voyage calls",
)


def test_embed_query_returns_correct_dimension():
    vec = embed_query("What was the quarterly revenue?")
    assert len(vec) == settings.embedding_dim


def test_embed_documents_returns_one_vector_per_input():
    docs = ["Revenue grew 12%.", "The office moved to a new floor."]
    vecs = embed_documents(docs)
    assert len(vecs) == 2
    assert all(len(v) == settings.embedding_dim for v in vecs)


def test_embed_documents_empty_list_returns_empty():
    assert embed_documents([]) == []


def test_similar_texts_embed_closer_than_dissimilar():
    import math

    def cosine(a, b):
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a))
        nb = math.sqrt(sum(y * y for y in b))
        return dot / (na * nb)

    query = embed_query("quarterly revenue growth")
    relevant = embed_documents(["Revenue increased 12% this quarter."])[0]
    irrelevant = embed_documents(["The cafeteria menu changed on Tuesday."])[0]

    assert cosine(query, relevant) > cosine(query, irrelevant)
