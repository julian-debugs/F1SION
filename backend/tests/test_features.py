"""Regression tests for Grand Prix vs Sprint session handling in the feature pipeline.

OpenF1 types Sprints as ``session_type == "Race"`` and Sprint Qualifying as
``session_type == "Qualifying"`` and lists them *before* the Grand Prix
sessions. These tests pin that the pipeline selects by ``session_name`` and
never lets Sprint data leak into the Sunday grid, pace, form or targets.

All data comes from an in-memory fake client; no network access.
"""
from __future__ import annotations

from typing import Any, Optional

import pytest

import importlib.util
import logging
from datetime import timezone
from pathlib import Path

from app.ml.features import _parse_date, build_weekend_features, is_grand_prix_race, resolve_weekend

CIRCUIT = "Lusail"


def _session(
    key: int,
    meeting: int,
    year: int,
    session_type: str,
    session_name: str,
    date_start: str,
    circuit: str = CIRCUIT,
    is_cancelled: bool = False,
) -> dict[str, Any]:
    """Session dict in the OpenF1 /sessions shape."""
    return {
        "session_key": key,
        "session_type": session_type,
        "session_name": session_name,
        "date_start": date_start,
        "date_end": date_start,
        "meeting_key": meeting,
        "circuit_key": 150,
        "circuit_short_name": circuit,
        "country_key": 1,
        "country_code": "XXX",
        "country_name": f"{circuit} country",
        "location": circuit,
        "gmt_offset": "03:00:00",
        "year": year,
        "is_cancelled": is_cancelled,
    }


def _sprint_weekend(meeting: int, base_key: int, year: int, day: str, circuit: str = CIRCUIT) -> list[dict]:
    """Sprint format in OpenF1 list order: FP1, SQ, Sprint, Quali, Race."""
    return [
        _session(base_key, meeting, year, "Practice", "Practice 1", f"{day}-01T13:30:00+00:00", circuit),
        _session(base_key + 1, meeting, year, "Qualifying", "Sprint Qualifying", f"{day}-01T17:30:00+00:00", circuit),
        _session(base_key + 2, meeting, year, "Race", "Sprint", f"{day}-02T13:00:00+00:00", circuit),
        _session(base_key + 3, meeting, year, "Qualifying", "Qualifying", f"{day}-02T17:00:00+00:00", circuit),
        _session(base_key + 4, meeting, year, "Race", "Race", f"{day}-03T16:00:00+00:00", circuit),
    ]


def _normal_weekend(meeting: int, base_key: int, year: int, day: str, circuit: str) -> list[dict]:
    """Conventional format: FP1-3, Quali, Race."""
    return [
        _session(base_key, meeting, year, "Practice", "Practice 1", f"{day}-01T11:30:00+00:00", circuit),
        _session(base_key + 1, meeting, year, "Practice", "Practice 2", f"{day}-01T15:00:00+00:00", circuit),
        _session(base_key + 2, meeting, year, "Practice", "Practice 3", f"{day}-02T11:30:00+00:00", circuit),
        _session(base_key + 3, meeting, year, "Qualifying", "Qualifying", f"{day}-02T15:00:00+00:00", circuit),
        _session(base_key + 4, meeting, year, "Race", "Race", f"{day}-03T15:00:00+00:00", circuit),
    ]


def _results(order: list[int], dnf: tuple[int, ...] = ()) -> list[dict[str, Any]]:
    """session_result shape; DNF drivers get position None."""
    out = []
    pos = 1
    for n in order:
        if n in dnf:
            out.append({"driver_number": n, "position": None, "dnf": True, "dns": False, "dsq": False})
        else:
            out.append({"driver_number": n, "position": pos, "dnf": False, "dns": False, "dsq": False})
            pos += 1
    return out


def _laps(best: dict[int, float], n_laps: int = 6) -> list[dict[str, Any]]:
    """Lap records: each driver laps at best+0.2s then sets ``best`` on the last lap."""
    laps = []
    for n, t in best.items():
        for i in range(1, n_laps + 1):
            laps.append({
                "driver_number": n,
                "lap_number": i,
                "lap_duration": t if i == n_laps else t + 0.2,
            })
    return laps


DRIVERS = [
    {"driver_number": 1, "name_acronym": "VER", "full_name": "Max VERSTAPPEN", "team_name": "Red Bull Racing", "team_colour": "3671C6", "headshot_url": None},
    {"driver_number": 4, "name_acronym": "NOR", "full_name": "Lando NORRIS", "team_name": "McLaren", "team_colour": "FF8000", "headshot_url": None},
    {"driver_number": 16, "name_acronym": "LEC", "full_name": "Charles LECLERC", "team_name": "Ferrari", "team_colour": "E8002D", "headshot_url": None},
]


class FakeOpenF1Client:
    """In-memory stand-in for OpenF1Client (same async method signatures)."""

    def __init__(
        self,
        sessions: list[dict[str, Any]],
        results: Optional[dict[int, list[dict]]] = None,
        laps: Optional[dict[int, list[dict]]] = None,
        weather: Optional[dict[int, list[dict]]] = None,
    ) -> None:
        self.sessions = sessions
        self.results = results or {}
        self.laps = laps or {}
        self.weather = weather or {}
        self.calls: list[tuple[str, Any]] = []

    async def get_sessions(self, year: int = 2024) -> list[dict[str, Any]]:
        return [s for s in self.sessions if s["year"] == year]

    async def get_drivers(self, session_key: int) -> list[dict[str, Any]]:
        self.calls.append(("drivers", session_key))
        return [dict(d) for d in DRIVERS]

    async def get_laps(self, session_key: int, driver_number: Optional[int] = None) -> list[dict[str, Any]]:
        self.calls.append(("laps", session_key))
        return self.laps.get(session_key, [])

    async def get_results(self, session_key: int) -> list[dict[str, Any]]:
        self.calls.append(("results", session_key))
        return self.results.get(session_key, [])

    async def get_weather(self, session_key: int) -> list[dict[str, Any]]:
        self.calls.append(("weather", session_key))
        return self.weather.get(session_key, [])


def _by_number(bundle: dict[str, Any]) -> dict[int, dict[str, Any]]:
    return {d["driver_number"]: d for d in bundle["drivers"]}


# --------------------------------------------------------------------------
# resolve_weekend
# --------------------------------------------------------------------------

async def test_normal_weekend_resolves_race_quali_and_three_practices() -> None:
    sessions = _normal_weekend(2000, 100, 2025, "2025-05", "Imola")
    client = FakeOpenF1Client(sessions)

    weekend = await resolve_weekend(client, 100)

    assert weekend["race"]["session_key"] == 104
    assert weekend["qualifying"]["session_key"] == 103
    assert sorted(weekend["practice"]) == ["Practice 1", "Practice 2", "Practice 3"]
    assert weekend["sprint_weekend"] is False
    assert weekend["sprint"] is None
    assert weekend["sprint_qualifying"] is None


@pytest.mark.parametrize("entry_key", [200, 201, 202, 203, 204])
async def test_sprint_weekend_any_key_resolves_to_sunday_race(entry_key: int) -> None:
    """FP1, Sprint Qualifying, Sprint, Qualifying and Race keys all resolve the same."""
    client = FakeOpenF1Client(_sprint_weekend(3000, 200, 2025, "2025-11"))

    weekend = await resolve_weekend(client, entry_key)

    assert weekend["race"]["session_key"] == 204
    assert weekend["race"]["session_name"] == "Race"
    assert weekend["qualifying"]["session_key"] == 203
    assert weekend["qualifying"]["session_name"] == "Qualifying"
    assert list(weekend["practice"]) == ["Practice 1"]
    assert weekend["sprint_weekend"] is True
    assert weekend["sprint"]["session_key"] == 202
    assert weekend["sprint_qualifying"]["session_key"] == 201


async def test_weekend_without_race_returns_none_not_sprint() -> None:
    """A meeting with only a Sprint must not be treated as having a race."""
    sessions = [s for s in _sprint_weekend(3000, 200, 2025, "2025-11") if s["session_name"] != "Race"]
    client = FakeOpenF1Client(sessions)

    weekend = await resolve_weekend(client, 202)

    assert weekend["race"] is None
    assert weekend["qualifying"]["session_name"] == "Qualifying"


async def test_testing_days_never_count_as_practice() -> None:
    sessions = [
        _session(9683, 1253, 2025, "Practice", "Day 1", "2025-02-26T07:00:00+00:00", "Sakhir"),
        _session(9684, 1253, 2025, "Practice", "Day 2", "2025-02-27T07:00:00+00:00", "Sakhir"),
        _session(9685, 1253, 2025, "Practice", "Day 3", "2025-02-28T07:00:00+00:00", "Sakhir"),
    ]
    client = FakeOpenF1Client(sessions)

    weekend = await resolve_weekend(client, 9684)

    assert weekend["practice"] == {}
    assert weekend["race"] is None
    assert weekend["qualifying"] is None


async def test_unknown_session_key_raises() -> None:
    client = FakeOpenF1Client(_normal_weekend(2000, 100, 2025, "2025-05", "Imola"))
    with pytest.raises(ValueError):
        await resolve_weekend(client, 999999)


def test_is_grand_prix_race_rejects_sprint() -> None:
    sprint, race = _sprint_weekend(3000, 200, 2025, "2025-11")[2], _sprint_weekend(3000, 200, 2025, "2025-11")[4]
    assert sprint["session_type"] == "Race"
    assert is_grand_prix_race(sprint) is False
    assert is_grand_prix_race(race) is True


# --------------------------------------------------------------------------
# build_weekend_features
# --------------------------------------------------------------------------

def _sprint_weekend_fixture() -> FakeOpenF1Client:
    """2025 sprint weekend at Lusail plus two prior sprint-format Lusail visits."""
    sessions = (
        _sprint_weekend(1000, 10, 2023, "2023-10")
        + _sprint_weekend(1100, 20, 2024, "2024-11")
        + _sprint_weekend(3000, 200, 2025, "2025-11")
    )
    results = {
        # Prior years: Sprint and Race results differ so leakage is visible.
        12: _results([16, 4, 1]),   # 2023 Sprint
        14: _results([1, 4, 16]),   # 2023 Race
        22: _results([16, 1, 4]),   # 2024 Sprint
        24: _results([1, 16, 4]),   # 2024 Race
        # Current weekend
        202: _results([16, 4, 1]),  # Sprint: LEC P1
        203: _results([4, 1, 16]),  # GP Qualifying: NOR pole
        201: _results([16, 1, 4]),  # Sprint Qualifying: LEC pole
    }
    laps = {
        200: _laps({1: 82.0, 4: 81.5, 16: 81.8}),   # FP1
        201: _laps({1: 79.0, 4: 79.3, 16: 78.5}),   # SQ: LEC fastest
        203: _laps({1: 78.9, 4: 78.6, 16: 79.4}),   # GP Quali: NOR fastest
    }
    weather = {
        202: [{"air_temperature": 30.0, "track_temperature": 40.0, "rainfall": 1}],  # wet Sprint
        203: [{"air_temperature": 20.0, "track_temperature": 25.0, "rainfall": 0}],
        204: [{"air_temperature": 20.0, "track_temperature": 25.0, "rainfall": 0}],
        200: [{"air_temperature": 20.0, "track_temperature": 25.0, "rainfall": 0}],
    }
    return FakeOpenF1Client(sessions, results=results, laps=laps, weather=weather)


async def test_sprint_weekend_grid_and_pace_come_from_gp_qualifying() -> None:
    client = _sprint_weekend_fixture()
    weekend = await resolve_weekend(client, 202)  # entered via the Sprint key

    bundle = await build_weekend_features(client, weekend["race"])
    d = _by_number(bundle)

    assert {n: d[n]["grid_position"] for n in d} == {4: 1, 1: 2, 16: 3}
    assert d[4]["quali_delta"] == 0.0
    assert d[16]["quali_delta"] == pytest.approx(0.8)
    # Sprint / Sprint Qualifying data is never fetched for features.
    assert ("laps", 201) not in client.calls
    assert ("results", 201) not in client.calls
    assert ("results", 202) not in client.calls
    assert ("weather", 202) not in client.calls
    # Wet Sprint must not flag the Grand Prix as wet.
    assert bundle["context"]["rain"] is False
    assert bundle["context"]["date"] == "2025-11-03T16:00:00+00:00"


async def test_sprint_weekend_context_and_data_quality_flags() -> None:
    client = _sprint_weekend_fixture()
    weekend = await resolve_weekend(client, 204)

    bundle = await build_weekend_features(client, weekend["race"])

    ctx = bundle["context"]
    assert ctx["sprint_weekend"] is True
    assert ctx["practice_sessions"] == ["Practice 1"]
    assert "Practice 1 only" in ctx["practice_note"]
    for d in bundle["drivers"]:
        assert d["data_quality"]["sprint_weekend"] is True
        assert d["data_quality"]["practice_session_count"] == 1


async def test_normal_weekend_context_flags() -> None:
    sessions = _normal_weekend(2000, 100, 2025, "2025-05", "Imola")
    client = FakeOpenF1Client(sessions, results={103: _results([1, 4, 16])})

    bundle = await build_weekend_features(client, sessions[4])

    assert bundle["context"]["sprint_weekend"] is False
    assert bundle["context"]["practice_note"] is None
    assert bundle["drivers"][0]["data_quality"]["practice_session_count"] == 3


async def test_sprint_weekend_track_history_counts_one_finish_per_year() -> None:
    client = _sprint_weekend_fixture()
    weekend = await resolve_weekend(client, 204)

    d = _by_number(await build_weekend_features(client, weekend["race"]))

    for n in (1, 4, 16):
        assert d[n]["track_races"] == 2
    # Only Grand Prix finishes: VER won both Races (Sprints went to LEC).
    assert d[1]["track_avg_finish"] == 1.0
    assert d[1]["track_best"] == 1.0
    assert d[16]["track_avg_finish"] == 2.5  # (3 + 2) / 2
    # Removed dead field (was always None, no consumers).
    assert all("track_avg_grid" not in row for row in d.values())


async def test_form_excludes_sprints_and_is_date_ordered() -> None:
    """meeting_key order disagrees with date order; >3 prior races; own Sprint present."""
    year = 2025
    sessions: list[dict] = []
    results: dict[int, list[dict]] = {}
    # (meeting_key, base_key, month, finishing order, sprint order or None)
    calendar = [
        (5005, 500, "2025-03", [16, 4, 1], None),            # oldest: outside last-3 window
        (5001, 510, "2025-04", [1, 4, 16], [16, 4, 1]),      # sprint weekend
        (5004, 520, "2025-05", [4, 1, 16], None),
        (5002, 530, "2025-06", [4, 16, 1], [16, 1, 4]),      # sprint weekend
        (5003, 540, "2025-08", [1, 16, 4], None),            # AFTER current race: excluded
    ]
    for meeting, base, month, order, sprint_order in calendar:
        if sprint_order:
            sessions += _sprint_weekend(meeting, base, year, month, circuit=f"C{meeting}")
            results[base + 2] = _results(sprint_order)
        else:
            sessions += _normal_weekend(meeting, base, year, month, circuit=f"C{meeting}")
        results[base + 4] = _results(order)
    # A cancelled race between them must not consume a last-3 slot.
    sessions.append(_session(599, 5006, year, "Race", "Race", "2025-06-20T13:00:00+00:00", "Cxl", is_cancelled=True))
    # Current weekend (sprint format) in July with the smallest meeting_key,
    # so the old meeting_key comparison would have selected nothing.
    sessions += _sprint_weekend(4000, 600, year, "2025-07")
    results[602] = _results([16, 4, 1], dnf=(1,))  # own Sprint, dated before the GP
    results[603] = _results([4, 1, 16])

    client = FakeOpenF1Client(sessions, results=results)
    weekend = await resolve_weekend(client, 602)
    d = _by_number(await build_weekend_features(client, weekend["race"]))

    # Last 3 GP races strictly before 2025-07-03: Apr, May, Jun.
    # VER: 1, 2, 3 -> 2.0 | NOR: 2, 1, 1 -> 1.33 | LEC: 3, 3, 2 -> 2.67
    assert d[1]["form_avg_finish"] == 2.0
    assert d[4]["form_avg_finish"] == 1.33
    assert d[16]["form_avg_finish"] == 2.67
    # Own Sprint DNF for VER is not counted; 3 races per driver.
    assert d[1]["dnf_rate"] == 0.0
    assert d[1]["dnf_races"] == 3
    fetched = {k for kind, k in client.calls if kind == "results"}
    assert fetched.isdisjoint({512, 532, 602, 504, 544, 599})


async def test_form_counts_gp_dnf() -> None:
    year = 2025
    sessions = _normal_weekend(5001, 500, year, "2025-04", "Imola") + _normal_weekend(5002, 600, year, "2025-05", "Monaco")
    results = {504: _results([1, 4, 16], dnf=(4,))}
    client = FakeOpenF1Client(sessions, results=results)

    d = _by_number(await build_weekend_features(client, sessions[-1]))

    assert d[4]["dnf_rate"] == 1.0
    assert d[4]["form_avg_finish"] is None
    assert d[1]["form_avg_finish"] == 1.0


# --------------------------------------------------------------------------
# Cancelled sessions, 2023 naming, date parsing, error logging
# --------------------------------------------------------------------------

def _with_cancelled(sessions: list[dict], session_name: str) -> list[dict]:
    return [dict(s, is_cancelled=True) if s["session_name"] == session_name else s for s in sessions]


async def test_cancelled_race_resolves_to_none() -> None:
    """A cancelled Race is never returned (the route then answers 404)."""
    sessions = _with_cancelled(_normal_weekend(2000, 100, 2023, "2023-05", "Imola"), "Race")
    client = FakeOpenF1Client(sessions)

    weekend = await resolve_weekend(client, 100)

    assert weekend["race"] is None
    assert weekend["qualifying"]["session_key"] == 103


async def test_cancelled_qualifying_resolves_to_none() -> None:
    sessions = _with_cancelled(_normal_weekend(2000, 100, 2025, "2025-05", "Imola"), "Qualifying")
    client = FakeOpenF1Client(sessions)

    weekend = await resolve_weekend(client, 104)

    assert weekend["qualifying"] is None
    assert weekend["race"]["session_key"] == 104


async def test_cancelled_sprint_is_ignored_but_race_kept() -> None:
    sessions = _with_cancelled(_sprint_weekend(3000, 200, 2025, "2025-11"), "Sprint")
    client = FakeOpenF1Client(sessions)

    weekend = await resolve_weekend(client, 202)  # Sprint key still resolves the weekend

    assert weekend["sprint"] is None
    assert weekend["sprint_weekend"] is True  # format unchanged: FP1 only
    assert weekend["race"]["session_key"] == 204
    assert weekend["qualifying"]["session_key"] == 203


async def test_2023_sprint_shootout_is_sprint_qualifying_not_gp_qualifying() -> None:
    sessions = _sprint_weekend(1000, 10, 2023, "2023-10")
    sessions[1] = dict(sessions[1], session_name="Sprint Shootout")
    client = FakeOpenF1Client(sessions)

    weekend = await resolve_weekend(client, 11)

    assert weekend["sprint_qualifying"]["session_key"] == 11
    assert weekend["qualifying"]["session_key"] == 13
    assert weekend["qualifying"]["session_name"] == "Qualifying"


async def test_sprint_shootout_alone_never_becomes_gp_qualifying() -> None:
    sessions = [s for s in _sprint_weekend(1000, 10, 2023, "2023-10") if s["session_name"] != "Qualifying"]
    sessions[1] = dict(sessions[1], session_name="Sprint Shootout")
    client = FakeOpenF1Client(sessions)

    weekend = await resolve_weekend(client, 14)

    assert weekend["qualifying"] is None
    assert weekend["sprint_qualifying"]["session_name"] == "Sprint Shootout"


def test_parse_date_mixed_naive_and_aware_are_comparable() -> None:
    naive = _parse_date("2025-04-06T05:00:00")
    aware_z = _parse_date("2025-04-06T06:00:00Z")
    aware_offset = _parse_date("2025-04-06T09:00:00+03:00")  # 06:00 UTC

    assert naive is not None and naive.tzinfo is not None
    assert naive.utcoffset() == timezone.utc.utcoffset(None)
    assert naive < aware_z  # must not raise TypeError
    assert aware_z == aware_offset
    assert sorted([aware_z, naive]) == [naive, aware_z]
    assert _parse_date(None) is None
    assert _parse_date("not a date") is None


async def test_form_with_mixed_naive_and_aware_dates() -> None:
    """Naive prior-race timestamps must not break the form window."""
    year = 2025
    prior = _normal_weekend(5001, 500, year, "2025-04", "Imola")
    prior[4] = dict(prior[4], date_start="2025-04-03T15:00:00")  # naive
    current = _normal_weekend(5002, 600, year, "2025-05", "Monaco")  # aware
    client = FakeOpenF1Client(prior + current, results={504: _results([4, 1, 16])})

    d = _by_number(await build_weekend_features(client, current[4]))

    assert d[4]["form_avg_finish"] == 1.0
    assert d[1]["form_avg_finish"] == 2.0
    assert d[1]["dnf_races"] == 1


async def test_form_failure_is_logged_and_surfaced_as_none(caplog: pytest.LogCaptureFixture) -> None:
    sessions = _normal_weekend(5001, 500, 2025, "2025-04", "Imola") + _normal_weekend(5002, 600, 2025, "2025-05", "Monaco")
    client = FakeOpenF1Client(sessions, results={504: _results([1, 4, 16])})
    real_get_sessions = client.get_sessions
    calls = {"n": 0}

    async def flaky_get_sessions(year: int = 2024) -> list[dict[str, Any]]:
        # First 8 calls are resolve_weekend (2023..2030); later ones (track history,
        # whose errors are tolerated, and the season form lookup) fail.
        calls["n"] += 1
        if calls["n"] > 8:
            raise RuntimeError("boom")
        return await real_get_sessions(year=year)

    client.get_sessions = flaky_get_sessions  # type: ignore[method-assign]

    with caplog.at_level(logging.WARNING, logger="app.ml.features"):
        d = _by_number(await build_weekend_features(client, sessions[-1]))

    assert d[1]["form_avg_finish"] is None
    assert d[1]["dnf_rate"] is None
    assert any("boom" in r.getMessage() for r in caplog.records)


# --------------------------------------------------------------------------
# scripts/train_model.py race selection (pure, no XGBoost import, no network)
# --------------------------------------------------------------------------

def _load_train_model():
    path = Path(__file__).resolve().parent.parent / "scripts" / "train_model.py"
    spec = importlib.util.spec_from_file_location("f1sion_train_model", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_train_model_selects_gp_races_only_date_ordered_one_per_meeting() -> None:
    train_model = _load_train_model()
    sessions = (
        _sprint_weekend(3000, 200, 2025, "2025-11")
        + _normal_weekend(2000, 100, 2025, "2025-05", "Imola")
        + [_session(599, 5006, 2025, "Race", "Race", "2025-06-20T13:00:00+00:00", "Cxl", is_cancelled=True)]
        + [_session(9683, 1253, 2025, "Practice", "Day 1", "2025-02-26T07:00:00+00:00", "Sakhir")]
    )
    # Duplicate Race row for the Imola meeting (later key) must be dropped.
    sessions.append(dict(sessions[9], session_key=105))

    selected = train_model.select_grand_prix_races(sessions)

    assert [s["session_key"] for s in selected] == [104, 204]
    assert all(s["session_name"] == "Race" for s in selected)
