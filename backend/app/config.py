"""Runtime configuration read from environment variables.

Kept dependency-free so both ``main.py`` (CORS) and the API routes (shutdown
guard) share a single source of truth for the allowed browser origins.
"""

from __future__ import annotations

import os

DEFAULT_CORS_ORIGINS = ("http://localhost:5173", "http://127.0.0.1:5173")
SHUTDOWN_HEADER = "X-F1SION-Action"
SHUTDOWN_HEADER_VALUE = "shutdown"


def allowed_origins() -> list[str]:
    """Return allowed browser origins (``F1SION_CORS_ORIGINS`` overrides, comma-separated)."""
    raw = os.environ.get("F1SION_CORS_ORIGINS", "")
    custom = [o.strip().rstrip("/") for o in raw.split(",") if o.strip() and o.strip() != "*"]
    return custom or list(DEFAULT_CORS_ORIGINS)


def shutdown_enabled() -> bool:
    """True only when the dev supervisor opted in with ``F1SION_ALLOW_SHUTDOWN=1``."""
    return os.environ.get("F1SION_ALLOW_SHUTDOWN") == "1"
