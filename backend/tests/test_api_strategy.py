"""Offline tests of the race-strategy endpoints with a stubbed OpenF1 client."""
from __future__ import annotations

import asyncio
from collections import Counter
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from app.api import routes
from app.main import app

RACE, SPRINT, CANCELLED, FUTURE = 100, 101, 102, 103
LAPS = 50
START = datetime(2026, 5, 3, 13, 0, tzinfo=timezone.utc)
TYRES = {"MEDIUM": (0.0, 0.10), "HARD": (0.6, 0.05)}


def _session(key: int, name: str, *, meeting: int = 1, days: int = 0, **extra: Any) -> dict[str, Any]:
    start = START + timedelta(days=days)
    return {
        "session_key": key, "meeting_key": meeting, "session_name": name,
        # OpenF1 labels the Sprint "Race" too.
        "session_type": "Race", "circuit_short_name": "Test",
        "date_start": start.isoformat(), "date_end": (start + timedelta(hours=2)).isoformat(), **extra,
    }


def _race_rows() -> dict[str, list[dict[str, Any]]]:
    """Ten cars on spread-out one- and two-stop strategies, without noise-free ties."""
    laps, stints, pit, finish = [], [], [], {}
    for i in range(10):
        number = i + 1
        plan = [("MEDIUM", 16 + i), ("HARD", LAPS)] if i % 2 else [("MEDIUM", 12 + i), ("HARD", 32 + i), ("MEDIUM", LAPS)]
        clock, first = 0.3 * i, 1
        for k, (compound, last) in enumerate(plan):
            stints.append({"driver_number": number, "stint_number": k + 1, "lap_start": first, "lap_end": last,
                           "compound": compound, "tyre_age_at_start": 0})
            offset, wear = TYRES[compound]
            for lap in range(first, last + 1):
                out, box = k > 0 and lap == first, k < len(plan) - 1 and lap == last
                seconds = 90 + 0.3 * i - 0.05 * lap + offset + wear * (lap - first) + 0.02 * ((lap * 7 + i) % 5)
                seconds += 5.0 * (lap == 1) + 18.0 * out + 4.0 * box
                laps.append({"driver_number": number, "lap_number": lap, "lap_duration": seconds, "is_pit_out_lap": out,
                             "date_start": (START + timedelta(seconds=clock)).isoformat()})
                clock += seconds
                if box:
                    pit.append({"driver_number": number, "lap_number": lap, "pit_duration": 21.0, "stop_duration": 2.5})
            first = last + 1
        finish[number] = clock
    order = sorted(finish, key=finish.__getitem__)
    results = [
        {"driver_number": n, "position": p, "number_of_laps": LAPS, "gap_to_leader": finish[n] - finish[order[0]],
         "dnf": False, "dns": False, "dsq": False}
        for p, n in enumerate(order, 1)
    ]
    return {
        "laps": laps, "stints": stints, "pit": pit, "results": results,
        "race_control": [{"date": START.isoformat(), "message": "GREEN LIGHT - PIT EXIT OPEN", "flag": "GREEN"}],
        "drivers": [{"driver_number": n, "name_acronym": f"D{n:02d}", "team_colour": "3671C6"} for n in finish],
    }


def _status_error(status: int) -> httpx.HTTPStatusError:
    request = httpx.Request("GET", "https://api.openf1.org/v1/secret-path")
    return httpx.HTTPStatusError("secret upstream text", request=request, response=httpx.Response(status, request=request))


class StubClient:
    def __init__(self) -> None:
        self.rows = _race_rows()
        self.errors: dict[str, Exception] = {}
        self.calls: Counter[str] = Counter()
        self.sessions = [
            _session(RACE, "Race"),
            _session(SPRINT, "Sprint", days=-1),
            _session(CANCELLED, "Race", meeting=2, days=7, is_cancelled=True),
            _session(FUTURE, "Race", meeting=3, days=3650),
        ]

    async def _get(self, name: str) -> list[dict[str, Any]]:
        self.calls[name] += 1
        await asyncio.sleep(0.01)
        if name in self.errors:
            raise self.errors[name]
        return self.rows[name]

    async def get_sessions(self, year: int) -> list[dict[str, Any]]:
        if "sessions" in self.errors:
            raise self.errors["sessions"]
        return self.sessions

    async def get_laps(self, key: int) -> list[dict[str, Any]]:
        return await self._get("laps")

    async def get_stints(self, key: int) -> list[dict[str, Any]]:
        return await self._get("stints")

    async def get_pit(self, key: int) -> list[dict[str, Any]]:
        return await self._get("pit")

    async def get_race_control(self, key: int) -> list[dict[str, Any]]:
        return await self._get("race_control")

    async def get_results(self, key: int) -> list[dict[str, Any]]:
        return await self._get("results")

    async def get_drivers(self, key: int) -> list[dict[str, Any]]:
        return await self._get("drivers")


@pytest.fixture
def stub(monkeypatch: pytest.MonkeyPatch) -> StubClient:
    fake = StubClient()
    monkeypatch.setattr(routes, "client", fake)
    routes._race_models.clear()
    routes._race_locks.clear()
    yield fake
    routes._race_models.clear()
    routes._race_locks.clear()


api = TestClient(app)


def analyse(key: int = RACE) -> httpx.Response:
    return api.get(f"/api/strategy/race?session_key={key}")


def simulate(changes: list[dict[str, Any]], key: int = RACE) -> httpx.Response:
    return api.post("/api/strategy/simulate", json={"session_key": key, "changes": changes})


ONE_STOP = {"driver_number": 1, "start_compound": "MEDIUM", "stops": [{"lap": 20, "compound": "HARD"}]}


def test_analysis(stub: StubClient) -> None:
    body = analyse().json()
    assert body["supported"], body["reason"]
    assert body["session_key"] == RACE and body["is_sprint_weekend"] is True
    assert body["category"] == "actual_result_with_fitted_model"
    assert body["drivers"][0]["team_colour"] == "#3671C6"
    assert body["drivers"][0]["full_name"] is None
    assert "green_p10" in body["pit_loss"]


def test_simulation(stub: StubClient) -> None:
    response = simulate([ONE_STOP])
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["category"] == "hypothetical_scenario" and body["changed"]
    assert "overtake_advantage_s" not in body
    assert next(r for r in body["result"] if r["driver_number"] == 1)["edited"]
    assert simulate([]).json()["changed"] is False


@pytest.mark.parametrize(
    "changes, text",
    [
        ([ONE_STOP, ONE_STOP], "only be changed once"),
        ([{**ONE_STOP, "driver_number": 99}], "did not take part"),
        ([{**ONE_STOP, "stops": []}], "different dry compounds"),
    ],
)
def test_refused_strategy_has_string_detail(stub: StubClient, changes: list[dict[str, Any]], text: str) -> None:
    response = simulate(changes)
    assert response.status_code == 422
    assert isinstance(response.json()["detail"], str) and text in response.json()["detail"]


@pytest.mark.parametrize(
    "changes",
    [
        [{**ONE_STOP, "start_compound": "WET"}],
        [{**ONE_STOP, "stops": [{"lap": 0, "compound": "HARD"}]}],
        [{**ONE_STOP, "stops": [{"lap": 5, "compound": "HARD"}] * 11}],
        [ONE_STOP] * 31,
    ],
)
def test_input_is_bounded(stub: StubClient, changes: list[dict[str, Any]]) -> None:
    assert simulate(changes).status_code == 422
    assert not stub.calls


@pytest.mark.parametrize(
    "key, text",
    [(999, "not a 2026 session"), (SPRINT, "Sprint session"), (CANCELLED, "cancelled"), (FUTURE, "not finished")],
)
def test_sessions_that_cannot_be_simulated(stub: StubClient, key: int, text: str) -> None:
    for response in (analyse(key), simulate([], key)):
        assert response.status_code == 404
        assert text in response.json()["detail"]
    assert not stub.calls and not routes._race_locks


def test_unsupported_race_is_200(stub: StubClient) -> None:
    stub.rows["stints"] = [{**s, "compound": "INTERMEDIATE"} for s in stub.rows["stints"]]
    response = analyse()
    assert response.status_code == 200
    assert response.json()["supported"] is False and "Wet" in response.json()["reason"]
    refused = simulate([])
    assert refused.status_code == 422 and "cannot be simulated" in refused.json()["detail"]


@pytest.mark.parametrize("name", ["laps", "stints", "pit", "race_control", "drivers"])
def test_missing_upstream_list_is_unsupported_and_not_cached(stub: StubClient, name: str) -> None:
    stub.errors[name] = _status_error(404)
    body = analyse().json()
    assert body["supported"] is False and name.replace("_", " ") in body["reason"]
    assert not any(d["editable"] for d in body["drivers"])
    assert simulate([]).status_code == 422
    assert not routes._race_models
    stub.errors.clear()
    assert analyse().json()["supported"] is True


def test_missing_result_is_404(stub: StubClient) -> None:
    stub.errors["results"] = _status_error(404)
    assert analyse().status_code == 404
    assert not routes._race_models


@pytest.mark.parametrize("name", ["sessions", "laps"])
@pytest.mark.parametrize("error", [_status_error(429), httpx.ConnectError("secret")])
def test_upstream_failure_is_502(stub: StubClient, name: str, error: Exception) -> None:
    stub.errors[name] = error
    response = analyse()
    assert response.status_code == 502 and "secret" not in response.text


def test_internal_error_does_not_leak(stub: StubClient, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(**_: Any) -> None:
        raise RuntimeError("secret internals")

    monkeypatch.setattr(routes, "analyse_race", boom)
    response = analyse()
    assert response.status_code == 500 and "secret" not in response.text


async def test_concurrent_calls_fit_once(stub: StubClient, monkeypatch: pytest.MonkeyPatch) -> None:
    fits = []
    real = routes.analyse_race
    monkeypatch.setattr(routes, "analyse_race", lambda **kw: (fits.append(1), real(**kw))[1])
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as http:
        responses = await asyncio.gather(*(http.get(f"/api/strategy/race?session_key={RACE}") for _ in range(4)))
    assert [r.status_code for r in responses] == [200] * 4
    assert len(fits) == 1 and stub.calls["laps"] == 1


def test_cache_is_bounded(stub: StubClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(routes, "RACE_CACHE_SIZE", 1)
    stub.sessions.append(_session(104, "Race", meeting=4, days=14))
    analyse(RACE)
    analyse(104)
    assert list(routes._race_models) == [104]
