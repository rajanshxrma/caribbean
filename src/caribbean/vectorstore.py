"""Postgres + pgvector store -- the cloud replacement for stacks' brute-force
NumPy JSON index. Same interface shape (add, search by cosine similarity,
same min_similarity threshold semantics) but backed by a real database so
multiple API instances can share one index instead of each holding its own
file on disk.
"""

from __future__ import annotations

from dataclasses import dataclass

import asyncpg
from pgvector.asyncpg import register_vector

from caribbean.chunker import Chunk
from caribbean.config import settings

_SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS chunks (
    id BIGSERIAL PRIMARY KEY,
    doc_id TEXT NOT NULL,
    source_file TEXT NOT NULL,
    page INTEGER NOT NULL,
    chunk_index INTEGER NOT NULL,
    text TEXT NOT NULL,
    embedding VECTOR({dim}) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS chunks_embedding_idx
    ON chunks USING hnsw (embedding vector_cosine_ops);
"""


@dataclass
class SearchResult:
    text: str
    source_file: str
    page: int
    chunk_index: int
    similarity: float


class VectorStore:
    def __init__(self, pool: asyncpg.Pool):
        self._pool = pool

    @classmethod
    async def connect(cls, database_url: str | None = None) -> "VectorStore":
        url = database_url or settings.database_url

        # register_vector (the pool's per-connection init) looks up the
        # `vector` type in pg_type -- which doesn't exist until `CREATE
        # EXTENSION vector` has run at least once. On a fresh database the
        # pool's very first connection would fail that lookup before we
        # ever get a chance to create the extension. Bootstrap it on a
        # plain, un-initialized connection first.
        bootstrap = await asyncpg.connect(url)
        try:
            await bootstrap.execute("CREATE EXTENSION IF NOT EXISTS vector")
        finally:
            await bootstrap.close()

        pool = await asyncpg.create_pool(url, init=register_vector)
        store = cls(pool)
        await store._ensure_schema()
        return store

    async def _ensure_schema(self) -> None:
        async with self._pool.acquire() as conn:
            await conn.execute(_SCHEMA.format(dim=settings.embedding_dim))

    async def add_chunks(self, doc_id: str, chunks: list[Chunk], embeddings: list[list[float]]) -> int:
        if len(chunks) != len(embeddings):
            raise ValueError(f"chunk/embedding count mismatch: {len(chunks)} vs {len(embeddings)}")
        if not chunks:
            return 0

        rows = [
            (doc_id, c.source_file, c.page, c.index, c.text, embeddings[i])
            for i, c in enumerate(chunks)
        ]
        async with self._pool.acquire() as conn:
            await conn.executemany(
                """
                INSERT INTO chunks (doc_id, source_file, page, chunk_index, text, embedding)
                VALUES ($1, $2, $3, $4, $5, $6)
                """,
                rows,
            )
        return len(rows)

    async def search(
        self, query_embedding: list[float], top_k: int = 5, min_similarity: float = 0.2
    ) -> list[SearchResult]:
        # pgvector's <=> is cosine DISTANCE; similarity = 1 - distance.
        # Filtering happens in Python (not SQL WHERE) so the threshold stays
        # symmetric with stacks' retriever.py semantics -- same min_similarity
        # meaning, same "drop below this and don't answer" behavior.
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT text, source_file, page, chunk_index,
                       1 - (embedding <=> $1) AS similarity
                FROM chunks
                ORDER BY embedding <=> $1
                LIMIT $2
                """,
                query_embedding,
                top_k,
            )
        return [
            SearchResult(
                text=r["text"],
                source_file=r["source_file"],
                page=r["page"],
                chunk_index=r["chunk_index"],
                similarity=r["similarity"],
            )
            for r in rows
            if r["similarity"] >= min_similarity
        ]

    async def close(self) -> None:
        await self._pool.close()
