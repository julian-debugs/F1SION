"""Smoke test for the FastAPI app (no network, lifespan not started)."""
from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import app


def test_health_ok():
    client = TestClient(app)  # not used as a context manager: no startup hooks
    resp = client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["service"] == "F1SION"
