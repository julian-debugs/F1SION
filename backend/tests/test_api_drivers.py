"""Offline tests for GET /api/sessions/{key}/drivers and prediction error mapping."""
from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.api import routes
from app.main import app

SESSIONS = [
    {"session_key": 1, "meeting_key": 9, "session_name": "Qualifying", "date_start": "2026-12-05T14:00:00+00:00", "year": 2026},
    {"session_key": 2, "meeting_key": 9, "session_name": "Race", "date_start": "2026-12-06T13:00:00+00:00", "year": 2026},
]


def _driver(n: int, acr: str) -> dict[str, Any]:
    return {"driver_number": n, "broadcast_name": f"X {acr}", "name_acronym": acr, "team_name": "T", "team_colour": "112233"}


class FakeClient:
    def __init__(self, drivers: dict[int, list], results: list, sessions: list = SESSIONS) -> None:
        self._drivers, self._results, self._sessions = drivers, results, sessions

    async def get_drivers(self, key: int) -> list:
        return self._drivers.get(key, [])

    async def get_results(self, key: int) -> list:
        return self._results

    async def get_sessions(self, year: int = 2024) -> list:
        return self._sessions if year == 2026 else []


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch):
    def _install(fake: FakeClient) -> TestClient:
        monkeypatch.setattr(routes, "client", fake)
        return TestClient(app)

    return _install


def test_result_row_with_unknown_driver_is_resolved_from_sibling_session(api) -> None:
    fake = FakeClient(
        {1: [_driver(1, "AAA")], 2: [_driver(1, "AAA"), _driver(51, "BBB")]},
        [{"position": 1, "driver_number": 1, "duration": [80.0, 79.0, 78.0]},
         {"position": 2, "driver_number": 51, "duration": [81.0, None, None]}],
    )
    body = api(fake).get("/api/sessions/1/drivers").json()
    assert [d["driver_number"] for d in body] == [1, 51]
    assert body[1]["name_acronym"] == "BBB" and body[1]["position"] == 2


def test_still_unknown_driver_gets_explicit_fallback_not_dropped(api) -> None:
    fake = FakeClient({1: [_driver(1, "AAA")]}, [
        {"position": 1, "driver_number": 1, "duration": [80.0, 79.0, 78.0]},
        {"position": 18, "driver_number": 51, "duration": [86.4, None, None]},
    ])
    body = api(fake).get("/api/sessions/1/drivers").json()
    entry = next(d for d in body if d["driver_number"] == 51)
    assert entry["name_acronym"] == "#51"
    assert entry["broadcast_name"] == "Driver #51"
    assert entry["team_name"] == "Unknown"
    assert entry["position"] == 18
    assert entry["headshot_url"] is None


def test_roster_driver_without_result_is_last_unclassified(api) -> None:
    fake = FakeClient({1: [_driver(1, "AAA"), _driver(31, "OCO")]}, [
        {"position": 1, "driver_number": 1, "duration": [80.0, 79.0, 78.0]},
    ])
    body = api(fake).get("/api/sessions/1/drivers").json()
    assert [d["driver_number"] for d in body] == [1, 31]
    assert body[0]["no_classification"] is False
    assert body[1]["position"] is None and body[1]["no_classification"] is True


def test_null_position_and_all_none_times_are_no_classification(api) -> None:
    fake = FakeClient({1: [_driver(1, "AAA"), _driver(2, "BBB"), _driver(3, "CCC")]}, [
        {"position": None, "driver_number": 2, "duration": [None, None, None]},
        {"position": 1, "driver_number": 1, "duration": [80.0, None, None]},
        {"position": 3, "driver_number": 3, "duration": [None, None, None]},
    ])
    body = api(fake).get("/api/sessions/1/drivers").json()
    assert [d["driver_number"] for d in body] == [1, 3, 2]
    assert [d["no_classification"] for d in body] == [False, True, True]
    assert body[2]["position"] is None


def test_predict_cancelled_weekend_is_404(api, monkeypatch: pytest.MonkeyPatch) -> None:
    sessions = [
        {"session_key": 1, "meeting_key": 9, "session_name": "Qualifying", "session_type": "Qualifying",
         "date_start": "2026-04-11T14:00:00+00:00", "year": 2026, "country_name": "Bahrain", "is_cancelled": True},
        {"session_key": 2, "meeting_key": 9, "session_name": "Race", "session_type": "Race",
         "date_start": "2026-04-12T14:00:00+00:00", "year": 2026, "country_name": "Bahrain", "is_cancelled": True},
    ]
    http = api(FakeClient({}, [], sessions))
    r = http.get("/api/predictions/race", params={"session_key": 1})
    assert r.status_code == 404 and "cancelled" in r.json()["detail"]
    r = http.get("/api/predictions/race", params={"session_key": 999})
    assert r.status_code == 404
