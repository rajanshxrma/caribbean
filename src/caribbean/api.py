"""FastAPI app: POST /ingest a document, POST /query it for a grounded,
cited answer. The deployed, multi-tenant sibling of stacks' CLI.
"""

from __future__ import annotations

import tempfile
import uuid
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, UploadFile
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from caribbean.auth import require_api_key
from caribbean.chunker import SUPPORTED_EXTENSIONS, chunk_file
from caribbean.config import settings
from caribbean.embeddings import embed_documents
from caribbean.generator import Answer, generate_answer
from caribbean.retriever import retrieve
from caribbean.vectorstore import VectorStore


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.store = await VectorStore.connect(settings.database_url)
    yield
    await app.state.store.close()


app = FastAPI(title="caribbean", lifespan=lifespan)


class IngestResponse(BaseModel):
    doc_id: str
    source_file: str
    chunks_ingested: int


class QueryRequest(BaseModel):
    question: str
    top_k: int = 5
    min_similarity: float = 0.2


class CitationOut(BaseModel):
    source_file: str
    page: int
    chunk_index: int
    text_snippet: str


class QueryResponse(BaseModel):
    answer: str
    citations: list[CitationOut]
    confidence: float
    source_count: int


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


@app.post("/ingest", response_model=IngestResponse)
async def ingest(file: UploadFile, api_key: str = Depends(require_api_key)) -> IngestResponse:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{suffix}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}",
        )

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as tmp:
        tmp.write(await file.read())
        tmp.flush()

        # chunk_file() names the source after the temp path -- overwrite with
        # the original upload filename so citations are meaningful to callers.
        chunks = await run_in_threadpool(chunk_file, tmp.name)
        chunks = [replace(c, source_file=file.filename) for c in chunks]

    if not chunks:
        raise HTTPException(status_code=422, detail="No extractable text found in the uploaded file")

    embeddings = await run_in_threadpool(embed_documents, [c.text for c in chunks])

    doc_id = str(uuid.uuid4())
    store: VectorStore = app.state.store
    count = await store.add_chunks(doc_id, chunks, embeddings)

    return IngestResponse(doc_id=doc_id, source_file=file.filename, chunks_ingested=count)


@app.post("/query", response_model=QueryResponse)
async def query(body: QueryRequest, api_key: str = Depends(require_api_key)) -> QueryResponse:
    store: VectorStore = app.state.store
    results = await retrieve(body.question, store, top_k=body.top_k, min_similarity=body.min_similarity)
    answer: Answer = await run_in_threadpool(generate_answer, body.question, results)

    return QueryResponse(
        answer=answer.text,
        citations=[
            CitationOut(
                source_file=c.source_file,
                page=c.page,
                chunk_index=c.chunk_index,
                text_snippet=c.text_snippet,
            )
            for c in answer.citations
        ],
        confidence=answer.confidence,
        source_count=answer.source_count,
    )
