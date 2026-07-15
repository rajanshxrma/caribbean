"""Query the vector store -- same shape as stacks' retriever.py, swapping
the on-device NLEmbedding query encoder for Voyage's asymmetric query
embedding.
"""

from __future__ import annotations

from starlette.concurrency import run_in_threadpool

from caribbean.embeddings import embed_query
from caribbean.vectorstore import SearchResult, VectorStore


async def retrieve(
    query: str, store: VectorStore, top_k: int = 5, min_similarity: float = 0.2
) -> list[SearchResult]:
    # embed_query is a blocking network call (Voyage's sync SDK) -- run off
    # the event loop so one slow embedding call doesn't stall every other
    # in-flight request this instance is serving.
    query_embedding = await run_in_threadpool(embed_query, query)
    return await store.search(query_embedding, top_k=top_k, min_similarity=min_similarity)
