"""Shared live-credential detection for gating real API calls in tests.
One source of truth so test_embeddings.py, test_retriever.py,
test_generator.py, and test_api.py all skip on the same signal.
"""

from __future__ import annotations

import os
from pathlib import Path

HAS_VOYAGE_KEY = bool(os.environ.get("CARIBBEAN_VOYAGE_API_KEY"))

HAS_ANTHROPIC_CREDENTIAL = bool(
    os.environ.get("CARIBBEAN_ANTHROPIC_API_KEY")
    or os.environ.get("ANTHROPIC_API_KEY")
    or Path("~/.config/anthropic/credentials/default.json").expanduser().exists()
)
