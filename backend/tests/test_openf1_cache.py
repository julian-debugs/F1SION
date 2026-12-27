"""Offline tests for the OpenF1 disk-cache validity policy (no network)."""
from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pytest

from app.data import openf1
from app.data.openf1 import OpenF1Client, SESSION_END_BUFFER

UTC = timezone.utc
START = datetime(2026, 12, 5, 14, 0, tzinfo=UTC)
END = datetime(2026, 12, 5, 15, 0, tzinfo=UTC)
KEY = 11432
SESSION = {"session_key": KEY, "date_start": START.isoformat(), "date_end": END.isoformat(), "year": 2026}


class Env:
    def __init__(self, client: OpenF1Client, cache: Path, calls: list[str], clock: dict[str, datetime]):
        self.client, self.cache, self.calls, self.clock = client, cache, calls, clock


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Env:
    monkeypatch.setattr(openf1, "CACHE_DIR", tmp_path)
    calls: list[str] = []
    clock = {"now": END + timedelta(days=3)}

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        return httpx.Response(200, json=[{"driver_number": 51, "name_acronym": "FRESH"}])

    client = OpenF1Client()
    client._http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr(OpenF1Client, "_now", staticmethod(lambda: clock["now"]))
    (tmp_path / "sessions_year=2026.json").write_text(json.dumps([SESSION]))
    return Env(client, tmp_path, calls, clock)


def _write(path: Path, data: list[dict], when: datetime) -> None:
    path.write_text(json.dumps(data))
    os.utime(path, (when.timestamp(), when.timestamp()))


async def test_stale_file_is_refetched_and_overwritten(env: Env) -> None:
    f = env.cache / f"drivers_session_key={KEY}.json"
    _write(f, [{"driver_number": 31, "name_acronym": "OCO"}], START - timedelta(days=30))
    out = await env.client.get_drivers(KEY)
    assert out[0]["name_acronym"] == "FRESH" and len(env.calls) == 1
    assert json.loads(f.read_text()) == out  # plain JSON list, overwritten
    assert await env.client.get_drivers(KEY) == out and len(env.calls) == 1  # now trusted


async def test_file_written_inside_buffer_is_stale(env: Env) -> None:
    f = env.cache / f"session_result_session_key={KEY}.json"
    _write(f, [{"driver_number": 1}], END + SESSION_END_BUFFER - timedelta(minutes=1))
    await env.client.get_results(KEY)
    assert len(env.calls) == 1


async def test_fresh_file_served_without_network(env: Env) -> None:
    f = env.cache / f"drivers_session_key={KEY}.json"
    _write(f, [{"driver_number": 51}], END + SESSION_END_BUFFER + timedelta(minutes=1))
    assert await env.client.get_drivers(KEY) == [{"driver_number": 51}]
    assert env.calls == []


async def test_session_in_progress_is_returned_but_not_persisted(env: Env) -> None:
    env.clock["now"] = START + timedelta(minutes=20)
    out = await env.client.get_drivers(KEY)
    assert out and len(env.calls) == 1
    assert not (env.cache / f"drivers_session_key={KEY}.json").exists()
    await env.client.get_drivers(KEY)
    assert len(env.calls) == 2  # not frozen: asked again


async def test_session_just_ended_within_buffer_not_persisted(env: Env) -> None:
    env.clock["now"] = END + timedelta(minutes=5)
    await env.client.get_laps(KEY)
    assert not any(env.cache.glob("laps_*.json"))


async def test_unknown_session_is_conservative(env: Env) -> None:
    f = env.cache / "drivers_session_key=99999.json"
    _write(f, [{"driver_number": 1}], env.clock["now"] - timedelta(days=1))
    assert (await env.client.get_drivers(99999))[0]["name_acronym"] == "FRESH"
    assert len(env.calls) == 1
    old = env.cache / "drivers_session_key=88888.json"
    _write(old, [{"driver_number": 2}], env.clock["now"] - timedelta(days=30))
    assert await env.client.get_drivers(88888) == [{"driver_number": 2}]
    assert len(env.calls) == 1


async def test_missing_date_end_assumes_start_plus_window(env: Env) -> None:
    (env.cache / "sessions_year=2026.json").write_text(
        json.dumps([{"session_key": 5, "date_start": START.isoformat(), "date_end": None}])
    )
    f = env.cache / "drivers_session_key=5.json"
    _write(f, [{"driver_number": 7}], START + timedelta(hours=2))  # inside start..end window
    await env.client.get_drivers(5)
    assert len(env.calls) == 1


async def test_sessions_ttl_current_year_vs_permanent_past_year(env: Env) -> None:
    now = env.clock["now"]
    cur = env.cache / "sessions_year=2026.json"
    _write(cur, [SESSION], now - timedelta(hours=7))
    await env.client.get_sessions(2026)
    assert len(env.calls) == 1  # expired TTL
    await env.client.get_sessions(2026)
    assert len(env.calls) == 1  # fresh within TTL
    past = env.cache / "sessions_year=2023.json"
    _write(past, [{"session_key": 1}], datetime(2024, 3, 1, tzinfo=UTC))  # written after 2023 ended
    assert await env.client.get_sessions(2023) == [{"session_key": 1}]
    assert len(env.calls) == 1  # permanent
    mid = env.cache / "sessions_year=2025.json"
    _write(mid, [{"session_key": 2}], datetime(2025, 6, 1, tzinfo=UTC))  # written mid-season
    await env.client.get_sessions(2025)
    assert len(env.calls) == 2


async def test_cache_is_valid_matches_get(env: Env) -> None:
    f = env.cache / f"drivers_session_key={KEY}.json"
    _write(f, [{"driver_number": 31}], START - timedelta(days=1))
    assert env.client.cache_is_valid("drivers", {"session_key": KEY}) is False
    assert env.client._get_cache_path("drivers", {"session_key": KEY}) == f  # path scheme unchanged
    _write(f, [{"driver_number": 51}], END + timedelta(hours=2))
    assert env.client.cache_is_valid("drivers", {"session_key": KEY}) is True


def test_cache_path_cannot_leave_the_cache_directory() -> None:
    client = OpenF1Client()
    normal = client._get_cache_path("car_data", {"session_key": 1, "date>=": "2026-12-05T14:00:00.000"})
    assert normal.name == "car_data_dategt==2026-12-05T14_00_00.000_session_key=1.json"
    hostile = client._get_cache_path("laps", {"session_key": "/../../etc/passwd"})
    assert hostile.parent == normal.parent


async def test_strategy_endpoints_are_session_scoped_and_cached(env: Env) -> None:
    for fetch, endpoint in (
        (env.client.get_stints, "stints"),
        (env.client.get_pit, "pit"),
        (env.client.get_race_control, "race_control"),
    ):
        before = len(env.calls)
        first = await fetch(KEY)
        assert env.calls[-1].endswith(f"/{endpoint}?session_key={KEY}")
        assert await fetch(KEY) == first
        assert len(env.calls) == before + 1  # second call served from disk
        assert (env.cache / f"{endpoint}_session_key={KEY}.json").exists()
