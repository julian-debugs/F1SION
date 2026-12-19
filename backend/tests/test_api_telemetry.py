"""Offline tests for the fastest-lap telemetry endpoint."""
from __future__ import annotations

import asyncio
from typing import Any

from fastapi.testclient import TestClient

from app.api import routes
from app.data.openf1 import OpenF1Client
from app.main import app

LAPS = [
    {"driver_number": 1, "lap_number": 3, "lap_duration": 90.0, "date_start": "2026-12-05T14:00:00+00:00"},
    {"driver_number": 1, "lap_number": 7, "lap_duration": 80.0, "date_start": "2026-12-05T14:10:00+00:00"},
]


def _car(second: float, brake: Any) -> dict[str, Any]:
    return {"date": f"2026-12-05T14:10:{second:06.3f}+00:00", "speed": 300, "throttle": 100, "brake": brake, "n_gear": 8}


def _client(car: list, results: list) -> OpenF1Client:
    client = OpenF1Client(cache_enabled=False)

    async def fake_get(endpoint: str, params: dict[str, Any] | None = None) -> list:
        return {"laps": LAPS, "car_data": car, "session_result": results}[endpoint]

    client.get = fake_get  # type: ignore[method-assign]
    return client


def test_samples_are_raw_and_brake_is_boolean() -> None:
    client = _client([_car(2.0, 100), _car(1.0, 0), _car(3.0, 104)], [])
    telemetry = asyncio.run(client.get_lap_telemetry(1, 1))
    assert telemetry is not None
    assert telemetry["lap_number"] == 7 and telemetry["lap_duration"] == 80.0
    assert [s["t"] for s in telemetry["samples"]] == [1.0, 2.0, 3.0]
    assert [s["brake"] for s in telemetry["samples"]] == [False, True, None]


def test_out_of_range_throttle_is_missing() -> None:
    bad = {**_car(2.0, 0), "throttle": 104}
    telemetry = asyncio.run(_client([_car(1.0, 0), bad], []).get_lap_telemetry(1, 1))
    assert telemetry is not None
    assert [s["throttle"] for s in telemetry["samples"]] == [100, None]


def test_endpoint_reports_classified_best(monkeypatch) -> None:
    client = _client([_car(1.0, 0), _car(2.0, 0)], [{"driver_number": 1, "duration": [81.0, 80.5, None]}])
    monkeypatch.setattr(routes, "client", client)
    body = TestClient(app).get("/api/sessions/1/drivers/1/telemetry").json()
    assert body["classified_best"] == 80.5 and body["lap_duration"] == 80.0


def test_no_car_data_is_404(monkeypatch) -> None:
    monkeypatch.setattr(routes, "client", _client([], []))
    assert TestClient(app).get("/api/sessions/1/drivers/1/telemetry").status_code == 404
