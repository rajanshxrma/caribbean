"""Grounded answer generation -- the cloud replacement for stacks'
generator.py (which called Apple's on-device Foundation Model). Same
discipline: answer only from retrieved context, cite sources, admit when
nothing relevant was found rather than guessing.

Uses claude-opus-4-8 per Anthropic's current API guidance -- this is the
non-negotiable default model unless a caller explicitly asks for another.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import anthropic

from caribbean.config import settings
from caribbean.vectorstore import SearchResult

# Explicit key when one's configured (production: a Fly secret under our own
# CARIBBEAN_ prefix, which the SDK won't discover on its own). Falls back to
# the bare constructor for local dev, which resolves ANTHROPIC_API_KEY /
# ANTHROPIC_AUTH_TOKEN / an `ant auth login` profile automatically.
_client = anthropic.Anthropic(api_key=settings.anthropic_api_key) if settings.anthropic_api_key else anthropic.Anthropic()

_INSTRUCTIONS = (
    "You are answering questions about a set of ingested documents. Rules: "
    "ONLY answer based on the provided context passages. Cite every claim "
    "with [source, page]. If the context doesn't contain relevant "
    "information, say plainly that the indexed documents don't cover that "
    "-- never guess or make something up. Be concise and specific."
)

# Adaptive thinking + effort are only valid on this tier of models -- Haiku
# 4.5 (used in tests to keep the no-mock suite cheap; thinking tokens bill
# the same whether shown or not, so this isn't just a model swap, it's the
# actual cost lever) rejects both parameters with a 400.
_ADAPTIVE_THINKING_MODELS = {
    "claude-opus-4-8",
    "claude-opus-4-7",
    "claude-opus-4-6",
    "claude-sonnet-5",
    "claude-sonnet-4-6",
    "claude-fable-5",
    "claude-mythos-5",
}


@dataclass
class Citation:
    source_file: str
    page: int
    chunk_index: int
    text_snippet: str


@dataclass
class Answer:
    text: str
    citations: list = field(default_factory=list)
    confidence: float = 0.0
    source_count: int = 0


def generate_answer(query: str, retrieved: list[SearchResult]) -> Answer:
    if not retrieved:
        return Answer(
            text="I don't have information about that in the indexed documents. "
            "Try ingesting a relevant file first via POST /ingest.",
        )

    context_parts = []
    citations = []
    for r in retrieved:
        label = f"[{r.source_file}, page {r.page}]"
        context_parts.append(f"{label}:\n{r.text}")
        citations.append(
            Citation(
                source_file=r.source_file,
                page=r.page,
                chunk_index=r.chunk_index,
                text_snippet=r.text[:150],
            )
        )
    context = "\n\n---\n\n".join(context_parts)

    request_kwargs: dict = dict(
        model=settings.generation_model,
        max_tokens=1024,
        system=_INSTRUCTIONS,
        messages=[{"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"}],
    )
    if settings.generation_model in _ADAPTIVE_THINKING_MODELS:
        request_kwargs["thinking"] = {"type": "adaptive"}
        request_kwargs["output_config"] = {"effort": "medium"}

    response = _client.messages.create(**request_kwargs)

    text = "".join(block.text for block in response.content if block.type == "text")
    avg_similarity = sum(r.similarity for r in retrieved) / len(retrieved)

    return Answer(
        text=text,
        citations=citations,
        confidence=round(avg_similarity, 3),
        source_count=len(retrieved),
    )
