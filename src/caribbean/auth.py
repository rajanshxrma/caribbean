"""API key auth + basic rate limiting.

In-memory rate limiting is a deliberate stage-1 simplification: it's correct
for a single Fly.io machine and wrong the moment the service scales to more
than one instance (each instance would enforce its own independent limit).
Flagged in the README as a known limitation, not hidden -- the fix is a
shared counter (Redis INCR + EXPIRE), not a bigger rewrite.
"""

from __future__ import annotations

import time
from collections import defaultdict, deque

from fastapi import Header, HTTPException, status

from caribbean.config import settings

_request_log: dict[str, deque] = defaultdict(deque)


def require_api_key(x_api_key: str = Header(...)) -> str:
    if x_api_key not in settings.allowed_api_keys:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid API key")

    _enforce_rate_limit(x_api_key)
    return x_api_key


def _enforce_rate_limit(api_key: str) -> None:
    now = time.monotonic()
    window_start = now - 60.0
    log = _request_log[api_key]

    while log and log[0] < window_start:
        log.popleft()

    if len(log) >= settings.rate_limit_per_minute:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Rate limit exceeded: {settings.rate_limit_per_minute} requests/minute",
        )

    log.append(now)
