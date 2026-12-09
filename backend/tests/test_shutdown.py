"""Tests for the hardened /api/shutdown and /api/health endpoints and CORS policy.

No signal is ever sent: ``os.kill`` is mocked and the delayed terminate task is
captured and run manually under a fake ``asyncio`` namespace.
"""
from __future__ import annotations

import asyncio
import importlib.util
import signal
import types
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.api import routes
from app.main import app

HEADERS = {"X-F1SION-Action": "shutdown"}
GOOD_ORIGIN = "http://localhost:5173"


class _Harness:
    def __init__(self) -> None:
        self.kills: list[tuple[int, int]] = []
        self.tasks: list = []

    def run_tasks(self) -> None:
        tasks, self.tasks = self.tasks, []
        for coro in tasks:
            asyncio.run(coro)


@pytest.fixture
def harness(monkeypatch: pytest.MonkeyPatch) -> _Harness:
    h = _Harness()

    def fake_kill(pid: int, sig: int) -> None:
        h.kills.append((pid, sig))

    async def fake_sleep(_: float) -> None:
        return None

    def fake_create_task(coro):
        h.tasks.append(coro)
        return None

    monkeypatch.setattr(routes.os, "kill", fake_kill)
    fake_asyncio = types.SimpleNamespace(sleep=fake_sleep, create_task=fake_create_task)
    monkeypatch.setattr(routes, "asyncio", fake_asyncio)
    monkeypatch.setattr(routes.os, "getpid", lambda: 424242)
    monkeypatch.delenv("F1SION_SUPERVISOR_PID", raising=False)
    monkeypatch.delenv("F1SION_CORS_ORIGINS", raising=False)
    monkeypatch.delenv("F1SION_ALLOW_SHUTDOWN", raising=False)
    return h


def loopback_client() -> TestClient:
    return TestClient(app, client=("127.0.0.1", 50000))


def test_health_shutdown_disabled_by_default(harness, monkeypatch):
    body = loopback_client().get("/api/health").json()
    assert body["shutdown_enabled"] is False


def test_health_shutdown_enabled_with_flag(harness, monkeypatch):
    monkeypatch.setenv("F1SION_ALLOW_SHUTDOWN", "1")
    assert loopback_client().get("/api/health").json()["shutdown_enabled"] is True


@pytest.mark.parametrize("value", ["0", "true", "yes", ""])
def test_health_only_exact_one_enables(harness, monkeypatch, value):
    monkeypatch.setenv("F1SION_ALLOW_SHUTDOWN", value)
    assert loopback_client().get("/api/health").json()["shutdown_enabled"] is False


def test_shutdown_403_when_flag_unset(harness):
    r = loopback_client().post("/api/shutdown", headers=HEADERS)
    assert r.status_code == 403
    assert harness.tasks == [] and harness.kills == []


def test_shutdown_403_missing_header(harness, monkeypatch):
    monkeypatch.setenv("F1SION_ALLOW_SHUTDOWN", "1")
    r = loopback_client().post("/api/shutdown")
    assert r.status_code == 403
    assert harness.tasks == [] and harness.kills == []


def test_shutdown_403_wrong_header_value(harness, monkeypatch):
    monkeypatch.setenv("F1SION_ALLOW_SHUTDOWN", "1")
    r = loopback_client().post("/api/shutdown", headers={"X-F1SION-Action": "nope"})
    assert r.status_code == 403
    assert harness.tasks == []


def test_shutdown_403_disallowed_origin(harness, monkeypatch):
    monkeypatch.setenv("F1SION_ALLOW_SHUTDOWN", "1")
    r = loopback_client().post(
        "/api/shutdown", headers={**HEADERS, "Origin": "http://evil.com"}
    )
    assert r.status_code == 403
    assert harness.tasks == [] and harness.kills == []


def test_shutdown_403_non_loopback_client(harness, monkeypatch):
    monkeypatch.setenv("F1SION_ALLOW_SHUTDOWN", "1")
    # Default TestClient host is "testclient", which is not loopback.
    r = TestClient(app).post("/api/shutdown", headers=HEADERS)
    assert r.status_code == 403
    r2 = TestClient(app, client=("203.0.113.5", 1234)).post("/api/shutdown", headers=HEADERS)
    assert r2.status_code == 403
    assert harness.tasks == [] and harness.kills == []


def test_shutdown_200_signals_supervisor(harness, monkeypatch):
    monkeypatch.setenv("F1SION_ALLOW_SHUTDOWN", "1")
    monkeypatch.setenv("F1SION_SUPERVISOR_PID", "4321")
    r = loopback_client().post(
        "/api/shutdown", headers={**HEADERS, "Origin": GOOD_ORIGIN}
    )
    assert r.status_code == 200
    assert r.json()["status"] == "shutting_down"
    assert harness.kills == []  # deferred until after the response
    harness.run_tasks()
    assert harness.kills == [(4321, signal.SIGTERM)]


def test_shutdown_200_without_origin_header(harness, monkeypatch):
    monkeypatch.setenv("F1SION_ALLOW_SHUTDOWN", "1")
    monkeypatch.setenv("F1SION_SUPERVISOR_PID", "4321")
    assert loopback_client().post("/api/shutdown", headers=HEADERS).status_code == 200
    harness.run_tasks()
    assert harness.kills == [(4321, signal.SIGTERM)]


@pytest.mark.parametrize("bad", ["abc", "1", "0", "-5", "12x", " ", ""])
def test_invalid_supervisor_pid_falls_back_to_self(harness, monkeypatch, bad):
    monkeypatch.setenv("F1SION_ALLOW_SHUTDOWN", "1")
    monkeypatch.setenv("F1SION_SUPERVISOR_PID", bad)
    assert loopback_client().post("/api/shutdown", headers=HEADERS).status_code == 200
    harness.run_tasks()
    assert harness.kills == [(424242, signal.SIGTERM)]


def test_dead_supervisor_falls_back_to_self(harness, monkeypatch):
    monkeypatch.setenv("F1SION_ALLOW_SHUTDOWN", "1")
    monkeypatch.setenv("F1SION_SUPERVISOR_PID", "4321")
    calls: list[int] = []

    def kill(pid: int, sig: int) -> None:
        calls.append(pid)
        if pid == 4321:
            raise ProcessLookupError

    monkeypatch.setattr(routes.os, "kill", kill)
    assert loopback_client().post("/api/shutdown", headers=HEADERS).status_code == 200
    harness.run_tasks()
    assert calls == [4321, 424242]


# --- CORS -----------------------------------------------------------------


def _load_fresh_app():
    """Execute app/main.py as a throwaway module so env vars apply at import time."""
    path = Path(routes.__file__).resolve().parent.parent / "main.py"
    spec = importlib.util.spec_from_file_location("_f1sion_main_cors_probe", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.app


def _preflight(a, origin: str):
    return TestClient(a).options(
        "/api/shutdown",
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "x-f1sion-action",
        },
    )


def test_cors_preflight_allows_localhost_dev_origin(harness):
    r = _preflight(_load_fresh_app(), GOOD_ORIGIN)
    assert r.status_code == 200
    assert r.headers.get("access-control-allow-origin") == GOOD_ORIGIN
    assert "x-f1sion-action" in r.headers.get("access-control-allow-headers", "").lower()


def test_cors_preflight_rejects_foreign_origin(harness):
    r = _preflight(_load_fresh_app(), "http://evil.com")
    assert r.status_code == 400
    assert "access-control-allow-origin" not in r.headers


def test_cors_wildcard_env_is_ignored(harness, monkeypatch):
    monkeypatch.setenv("F1SION_CORS_ORIGINS", "*")
    fresh = _load_fresh_app()
    r = _preflight(fresh, "http://evil.com")
    assert r.status_code == 400
    assert r.headers.get("access-control-allow-origin") not in ("*", "http://evil.com")
    # falls back to defaults
    assert _preflight(fresh, GOOD_ORIGIN).status_code == 200


def test_cors_custom_origin_env(harness, monkeypatch):
    monkeypatch.setenv("F1SION_CORS_ORIGINS", "*, http://example.test:3000/")
    fresh = _load_fresh_app()
    r = _preflight(fresh, "http://example.test:3000")
    assert r.status_code == 200
    assert r.headers.get("access-control-allow-origin") == "http://example.test:3000"
    assert _preflight(fresh, "http://evil.com").status_code == 400
