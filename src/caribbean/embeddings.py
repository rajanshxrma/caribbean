"""Cloud embedding layer -- Voyage AI, replacing stacks' on-device Apple
NLEmbedding. Voyage is Anthropic's recommended embedding partner, so the
service's vendor story stays coherent end to end: Voyage for embeddings,
Claude for generation.

Voyage distinguishes document vs. query embeddings (asymmetric encoders
tuned for retrieval) -- unlike NLEmbedding's single sentenceEmbedding()
call, we must pass input_type explicitly at every call site.
"""

from __future__ import annotations

import voyageai

from caribbean.config import settings

_client = voyageai.Client(api_key=settings.voyage_api_key)


def embed_documents(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    result = _client.embed(texts, model=settings.embedding_model, input_type="document")
    return result.embeddings


def embed_query(text: str) -> list[float]:
    result = _client.embed([text], model=settings.embedding_model, input_type="query")
    return result.embeddings[0]
