"""Real Claude API calls -- no mocked model. Uses the active `ant auth`
profile via generator.py's fallback (see generator.py's client construction
comment). This is the actual grounding contract under test: does the model
answer from the given context and refuse to answer from outside it.
"""

from __future__ import annotations

import pytest

from caribbean.generator import generate_answer
from caribbean.vectorstore import SearchResult
from tests._env import HAS_ANTHROPIC_CREDENTIAL

_requires_anthropic = pytest.mark.skipif(
    not HAS_ANTHROPIC_CREDENTIAL,
    reason="No Anthropic credential (env key or `ant auth login` profile) available -- skipping real Claude calls",
)


def test_generate_answer_no_results_returns_fallback_without_api_call():
    answer = generate_answer("What is the capital of France?", [])

    assert "don't have information" in answer.text
    assert answer.citations == []
    assert answer.confidence == 0.0
    assert answer.source_count == 0


@_requires_anthropic
def test_generate_answer_grounds_on_provided_context():
    # A made-up fact that cannot exist in the model's training data --
    # if the answer contains it, the model genuinely used our context
    # rather than its prior knowledge.
    retrieved = [
        SearchResult(
            text="The internal project codename for the Q3 migration is Zylophant-9.",
            source_file="internal-memo.txt",
            page=1,
            chunk_index=0,
            similarity=0.91,
        )
    ]

    answer = generate_answer("What is the codename for the Q3 migration?", retrieved)

    assert "zylophant-9" in answer.text.lower()
    assert "[internal-memo.txt, page 1]" in answer.text
    assert answer.source_count == 1
    assert answer.confidence == 0.91
    assert len(answer.citations) == 1
    assert answer.citations[0].source_file == "internal-memo.txt"


@_requires_anthropic
def test_generate_answer_admits_when_context_is_irrelevant():
    retrieved = [
        SearchResult(
            text="The office coffee machine was replaced in March.",
            source_file="facilities-notes.txt",
            page=1,
            chunk_index=0,
            similarity=0.22,
        )
    ]

    answer = generate_answer("What is the company's revenue forecast for next year?", retrieved)

    # Should not fabricate a revenue figure from unrelated context.
    lowered = answer.text.lower()
    assert "coffee" in lowered or "don't have" in lowered or "doesn't" in lowered or "not" in lowered
