"""Collects the per-race training/evaluation dataset for the race model.

For every Grand Prix of the requested seasons this builds the *exact*
inference feature bundle (``app.ml.features.build_weekend_features``) and
stores it raw (un-imputed, ``None`` kept) together with the official race
``session_result`` rows, one JSON file per season under
``backend/cache/ml/`` (gitignored). Evaluation and training then run fully
offline from those files.

Network etiquette: OpenF1 responses are disk-cached by ``OpenF1Client``;
this module adds an in-memory memo (empty responses are not disk-cached,
e.g. the 2028-2030 calendars requested by ``resolve_weekend``), a minimum
interval between *uncached* requests and a long back-off on HTTP 429.
Re-running resumes from the cache.

Usage::

    cd backend && .venv/bin/python scripts/ml_dataset.py --years 2023 2024 2025 2026
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import httpx  # noqa: E402

from app.data.openf1 import OpenF1Client  # noqa: E402
from app.ml.features import (  # noqa: E402
    FEATURE_SCHEMA_VERSION,
    _parse_date,
    build_weekend_features,
    is_grand_prix_race,
)

DATASET_DIR = Path(__file__).resolve().parent.parent / "cache" / "ml"
DEFAULT_YEARS = [2023, 2024, 2025, 2026]
MIN_INTERVAL_S = 2.2           # <= ~27 uncached requests per minute
BACKOFF_429_S = (20.0, 60.0, 120.0)
# OpenF1 answers "no data" with HTTP 404. Only for these endpoints is that an
# expected, benign answer that becomes ``[]``: ``starting_grid`` (not
# published for every session) and ``sessions`` (calendars of future years
# requested by resolve_weekend). Every other 404 is raised and counted.
NOT_FOUND_AS_EMPTY = frozenset({"starting_grid", "sessions"})
# Errors raised by the client but swallowed by the feature pipeline (it
# degrades to missing values) are counted per race; above this total the
# collection aborts instead of silently writing a degraded dataset.
MAX_SWALLOWED_ERRORS = 5
# Races skipped for any reason other than "cancelled" or "not yet run" (no
# results, missing qualifying data, feature build failure). Above this per
# season the collection aborts: the season would be silently thinned out.
MAX_UNEXPECTED_SKIPS = 2
EXPECTED_SKIP_REASONS = ("cancelled", "not yet run")


class ThrottledOpenF1Client(OpenF1Client):
    """OpenF1Client with an in-memory memo and polite pacing of cache misses."""

    def __init__(self) -> None:
        super().__init__(cache_enabled=True)
        self._memo: dict[str, list[dict[str, Any]]] = {}
        self._last_network = 0.0
        self.network_calls = 0
        self.errors: list[str] = []  # exceptions raised to callers (reset per race)

    async def get(self, endpoint: str, params: Optional[dict[str, Any]] = None) -> list[dict[str, Any]]:
        params = params or {}
        try:
            return await self._get(endpoint, params)
        except Exception as exc:
            self.errors.append(f"{endpoint} {params}: {exc!r}"[:300])
            raise

    async def _get(self, endpoint: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        key = json.dumps([endpoint, sorted(params.items())], default=str)
        if key in self._memo:
            return self._memo[key]
        # A real cache hit only if the file exists AND is trustworthy (not
        # written before its session ended, calendar TTL not expired); stale
        # files take the throttled network path below like any miss.
        if self.cache_is_valid(endpoint, params):
            data = await super().get(endpoint, params)
            self._memo[key] = data
            return data
        for attempt in range(len(BACKOFF_429_S) + 1):
            wait = MIN_INTERVAL_S - (time.monotonic() - self._last_network)
            if wait > 0:
                await asyncio.sleep(wait)
            self._last_network = time.monotonic()
            self.network_calls += 1
            try:
                data = await super().get(endpoint, params)
                break
            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code
                if status == 404 and endpoint in NOT_FOUND_AS_EMPTY:
                    data = []
                    break
                if status != 429 and status < 500 or attempt == len(BACKOFF_429_S):
                    raise
                print(f"    .. HTTP {status} on {endpoint}, backing off {BACKOFF_429_S[attempt]:.0f}s", flush=True)
                await asyncio.sleep(BACKOFF_429_S[attempt])
        self._memo[key] = data
        return data


def select_grand_prix_races(sessions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Grand Prix race sessions, one per meeting, in date order.

    Selects by ``session_name`` (``is_grand_prix_race``), not ``session_type``:
    OpenF1 types Sprints as ``"Race"`` too. Cancelled races are dropped and
    only the first ``"Race"`` row per ``meeting_key`` is kept.
    """
    race_sessions = [s for s in sessions if is_grand_prix_race(s) and not s.get("is_cancelled")]
    race_sessions.sort(key=lambda s: s.get("date_start") or "")
    selected: list[dict[str, Any]] = []
    seen: set[Any] = set()
    for race in race_sessions:
        if race.get("meeting_key") in seen:
            continue
        seen.add(race.get("meeting_key"))
        selected.append(race)
    return selected


async def _quali_results(client: OpenF1Client, race: dict[str, Any]) -> list[dict[str, Any]]:
    sessions = await client.get_sessions(year=race["year"])
    quali = next(
        (
            s for s in sessions
            if s.get("meeting_key") == race.get("meeting_key")
            and s.get("session_name") == "Qualifying"
            and not s.get("is_cancelled")
        ),
        None,
    )
    return await client.get_results(quali["session_key"]) if quali else []


def dataset_path(year: int) -> Path:
    return DATASET_DIR / f"races_{year}.json"


async def collect_season(client: OpenF1Client, year: int, now: datetime) -> dict[str, Any]:
    """Builds raw feature bundles + race results for every usable GP of ``year``."""
    sessions = await client.get_sessions(year=year)
    all_races = [s for s in sessions if is_grand_prix_race(s)]
    races: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for s in all_races:
        if s.get("is_cancelled"):
            skipped.append({"circuit": s.get("circuit_short_name"), "date": s.get("date_start"), "reason": "cancelled"})
    for rnd, race in enumerate(select_grand_prix_races(sessions), start=1):
        label = f"{year} R{rnd:02d} {race.get('circuit_short_name')}"
        start = _parse_date(race.get("date_start"))
        info = {"circuit": race.get("circuit_short_name"), "date": race.get("date_start")}
        if start is None or start >= now:
            skipped.append({**info, "reason": "not yet run (future / provisional calendar)"})
            print(f"  - {label}: future, skipped", flush=True)
            continue
        try:
            results = await client.get_results(race["session_key"])
        except Exception as exc:  # noqa: BLE001
            skipped.append({**info, "reason": f"results fetch failed: {exc!r}"})
            print(f"  ! {label}: results failed {exc!r}", flush=True)
            continue
        if not results:
            skipped.append({**info, "reason": "no race results published"})
            print(f"  - {label}: no results", flush=True)
            continue
        errors_before = len(getattr(client, "errors", []))
        try:
            bundle = await build_weekend_features(client, race)
            quali = await _quali_results(client, race)
        except Exception as exc:  # noqa: BLE001
            skipped.append({**info, "reason": f"feature build failed: {exc!r}"})
            print(f"  ! {label}: features failed {exc!r}", flush=True)
            continue
        swallowed = list(getattr(client, "errors", [])[errors_before:])
        if swallowed:
            print(f"  ! {label}: {len(swallowed)} swallowed client error(s): {swallowed}", flush=True)
        if not bundle["drivers"] or all(d.get("quali_delta") is None for d in bundle["drivers"]):
            skipped.append({**info, "reason": "no qualifying laps/drivers"})
            print(f"  - {label}: no qualifying data", flush=True)
            continue
        races.append(
            {
                "season": year,
                "round": rnd,
                "race_session_key": race["session_key"],
                "meeting_key": race.get("meeting_key"),
                "circuit": race.get("circuit_short_name"),
                "date": race.get("date_start"),
                "context": bundle["context"],
                "drivers": bundle["drivers"],
                "results": results,
                # Qualifying classification, for the serving stress test only.
                "quali_results": quali,
                "client_errors": swallowed,
            }
        )
        print(f"  + {label}: {len(bundle['drivers'])} drivers, rain={bundle['context'].get('rain')}", flush=True)
    return {
        "season": year,
        "fetched_at": now.isoformat(),
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "races": races,
        "skipped": skipped,
    }


async def collect(years: list[int]) -> None:
    client = ThrottledOpenF1Client()
    now = datetime.now(timezone.utc)
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    for year in years:
        print(f"Season {year}", flush=True)
        season = await collect_season(client, year, now)
        problem = season_problem(season)
        if problem:
            raise SystemExit(f"Season {year}: {problem}; dataset NOT written. Inspect the log, then re-run.")
        dataset_path(year).write_text(json.dumps(season))
        print(
            f"Season {year}: {len(season['races'])} usable races, {len(season['skipped'])} skipped "
            f"(network calls so far: {client.network_calls})",
            flush=True,
        )


def unexpected_skips(season: dict[str, Any]) -> list[dict[str, Any]]:
    """Skipped races whose reason is not cancelled / not yet run."""
    return [
        s for s in season.get("skipped", [])
        if not str(s.get("reason", "")).startswith(EXPECTED_SKIP_REASONS)
    ]


def season_problem(season: dict[str, Any]) -> Optional[str]:
    """Reason to refuse writing a collected season, or None if acceptable."""
    swallowed = sum(len(r.get("client_errors") or []) for r in season.get("races", []))
    if swallowed > MAX_SWALLOWED_ERRORS:
        return f"{swallowed} swallowed client errors (> {MAX_SWALLOWED_ERRORS})"
    unexpected = unexpected_skips(season)
    if len(unexpected) > MAX_UNEXPECTED_SKIPS:
        return f"{len(unexpected)} unexpectedly skipped races (> {MAX_UNEXPECTED_SKIPS}): {unexpected}"
    for s in unexpected:
        print(f"  WARNING: skipped {s.get('circuit')} {s.get('date')}: {s.get('reason')}", flush=True)
    return None


def load_dataset(years: list[int]) -> list[dict[str, Any]]:
    """Loads collected seasons; raises if a season was not collected yet."""
    out: list[dict[str, Any]] = []
    for year in years:
        path = dataset_path(year)
        if not path.exists():
            raise FileNotFoundError(f"{path} missing - run scripts/ml_dataset.py --years {year}")
        out.append(json.loads(path.read_text()))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect the F1SION race-model dataset")
    parser.add_argument("--years", type=int, nargs="+", default=DEFAULT_YEARS)
    args = parser.parse_args()
    asyncio.run(collect(args.years))


if __name__ == "__main__":
    main()
