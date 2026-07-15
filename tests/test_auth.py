from __future__ import annotations

import time

import pytest
from fastapi import HTTPException

from caribbean import auth
from caribbean.config import settings


@pytest.fixture(autouse=True)
def _configure_keys(monkeypatch):
    monkeypatch.setattr(settings, "api_keys", "valid-key-1,valid-key-2")
    monkeypatch.setattr(settings, "rate_limit_per_minute", 3)
    auth._request_log.clear()
    yield
    auth._request_log.clear()


def test_require_api_key_accepts_valid_key():
    assert auth.require_api_key(x_api_key="valid-key-1") == "valid-key-1"


def test_require_api_key_rejects_unknown_key():
    with pytest.raises(HTTPException) as exc_info:
        auth.require_api_key(x_api_key="not-a-real-key")
    assert exc_info.value.status_code == 401


def test_rate_limit_allows_up_to_configured_limit():
    for _ in range(3):
        auth.require_api_key(x_api_key="valid-key-1")


def test_rate_limit_blocks_over_configured_limit():
    for _ in range(3):
        auth.require_api_key(x_api_key="valid-key-1")

    with pytest.raises(HTTPException) as exc_info:
        auth.require_api_key(x_api_key="valid-key-1")
    assert exc_info.value.status_code == 429


def test_rate_limit_is_per_key_not_global():
    for _ in range(3):
        auth.require_api_key(x_api_key="valid-key-1")

    # A different key should not be affected by key-1's exhausted quota.
    assert auth.require_api_key(x_api_key="valid-key-2") == "valid-key-2"


def test_rate_limit_window_expires(monkeypatch):
    fake_now = [time.monotonic()]
    monkeypatch.setattr(time, "monotonic", lambda: fake_now[0])

    for _ in range(3):
        auth.require_api_key(x_api_key="valid-key-1")

    fake_now[0] += 61.0  # advance past the 60s window

    assert auth.require_api_key(x_api_key="valid-key-1") == "valid-key-1"
