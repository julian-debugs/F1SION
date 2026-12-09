"""Shared pytest fixtures. Tests must never touch the live OpenF1 API."""
from __future__ import annotations

import sys
from pathlib import Path

import httpx
import pytest

# Make `app` importable regardless of where pytest is invoked from.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture(autouse=True)
def _block_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail loudly if any test attempts an outbound httpx request."""

    def _refuse(*args: object, **kwargs: object) -> None:
        raise RuntimeError("Network access is disabled in tests (OpenF1 must not be called).")

    # Patch the real network transports only; TestClient uses its own ASGI transport.
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", _refuse)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", _refuse)
