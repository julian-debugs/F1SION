"""Feature engineering for the F1SION race predictor.

Builds a per-driver feature bundle for a Grand Prix weekend from OpenF1
data: practice/qualifying pace, long-run pace, grid position, track
history and recent form, plus weekend context (weather, circuit).

All OpenF1 responses are served through the cached client, so repeated
predictions and training runs are fast and rate-limit friendly.
"""

from __future__ import annotations

import logging
import statistics
from datetime import datetime, timezone
from typing import Any, Optional

from app.data.openf1 import OpenF1Client

logger = logging.getLogger(__name__)

PRACTICE_SESSION_NAMES = ("Practice 1", "Practice 2", "Practice 3")

# OpenF1 labels Sprints with session_type "Race" and Sprint Qualifying with
# session_type "Qualifying", so the Grand Prix sessions must be selected by
# ``session_name``. Pre-season test days ("Day 1".."Day 3") carry
# session_type "Practice" and are excluded by the practice name whitelist.
RACE_SESSION_NAME = "Race"
QUALIFYING_SESSION_NAME = "Qualifying"
SPRINT_SESSION_NAME = "Sprint"
SPRINT_QUALIFYING_SESSION_NAME = "Sprint Qualifying"
# 2023 called sprint qualifying "Sprint Shootout". Only ever used for the
# optional ``sprint_qualifying`` context key, never as Grand Prix Qualifying.
SPRINT_QUALIFYING_SESSION_NAMES = (SPRINT_QUALIFYING_SESSION_NAME, "Sprint Shootout")

# Outlier cap for long-run pace: laps slower than this multiple of the
# driver's own practice best are treated as traffic/lift-and-coast runs.
LONG_RUN_OUTLIER_FACTOR = 1.10

# Version of the feature *semantics*. Bump it whenever the meaning or the
# computation of any feature in the bundle changes (inputs, filters, joins,
# units, imputation-relevant None rules), so datasets, evaluation reports and
# model artifacts built for older semantics are refused instead of silently
# mixing train/serve definitions. History:
#   1 - original pipeline (race-session weather, number-joined history/form)
#   2 - 2026-12-09: pre-race-only weather, identity-joined history/form,
#       one grid source per race (starting_grid / quali result / lap order)
FEATURE_SCHEMA_VERSION = 2

# Points table used to translate finishing positions into championship value.
F1_POINTS = [25, 18, 15, 12, 10, 8, 6, 4, 2, 1]


def is_grand_prix_race(session: dict[str, Any]) -> bool:
    """True for the Sunday Grand Prix only (never a Sprint or test session)."""
    return session.get("session_name") == RACE_SESSION_NAME


def _parse_date(value: Any) -> Optional[datetime]:
    """Parses an OpenF1 ISO-8601 timestamp into an aware UTC-comparable datetime.

    Naive timestamps (no offset) are assumed to be UTC, so naive and aware
    values can always be compared. Returns ``None`` if missing/invalid.
    """
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def _driver_key(result: dict[str, Any]) -> tuple[Optional[str], Optional[int]]:
    """Stable identity for joining data across sessions."""
    return result.get("name_acronym"), result.get("driver_number")


async def resolve_weekend(
    client: OpenF1Client, session_key: int
) -> dict[str, Any]:
    """Resolves any session of a Grand Prix weekend into its full weekend.

    Returns a dict with the Grand Prix race session, its practice/qualifying
    siblings (matched by ``meeting_key``) and shared meeting metadata. Any
    session of the weekend -- including Sprint or Sprint Qualifying keys --
    resolves to the Sunday ``"Race"`` and the Grand Prix ``"Qualifying"``.
    ``race`` is ``None`` when the meeting has no ``"Race"`` session (e.g.
    pre-season testing) or the Race is cancelled; it never falls back to the
    Sprint. Cancelled sessions are never returned for any named key.

    ``sprint`` / ``sprint_qualifying`` are exposed for context only and must
    not feed the Grand Prix grid, pace, form or training targets.
    """
    # Fetch calendars broadly but rely on the disk cache for anything but the
    # current season, so repeated calls are near-instant.
    all_sessions: list[dict[str, Any]] = []
    for year in range(2023, 2031):
        try:
            all_sessions.extend(await client.get_sessions(year=year))
        except Exception:
            continue

    anchor = next((s for s in all_sessions if s.get("session_key") == session_key), None)
    if anchor is None:
        raise ValueError(f"Unknown session_key {session_key}")

    weekend_sessions = [s for s in all_sessions if s.get("meeting_key") == anchor["meeting_key"]]

    def _pick(*session_names: str) -> Optional[dict[str, Any]]:
        candidates = [
            s
            for s in weekend_sessions
            if s.get("session_name") in session_names and not s.get("is_cancelled")
        ]
        return candidates[0] if candidates else None

    sprint = _pick(SPRINT_SESSION_NAME)
    # The weekend *format* is a sprint weekend even if the Sprint itself was
    # cancelled (FP1 is still the only practice), so count cancelled ones here.
    is_sprint_format = any(
        s.get("session_name") in (SPRINT_SESSION_NAME, *SPRINT_QUALIFYING_SESSION_NAMES)
        for s in weekend_sessions
    )

    return {
        "year": anchor.get("year"),
        "meeting_key": anchor.get("meeting_key"),
        "circuit_short_name": anchor.get("circuit_short_name"),
        "country_name": anchor.get("country_name"),
        "location": anchor.get("location"),
        "race": _pick(RACE_SESSION_NAME),
        "qualifying": _pick(QUALIFYING_SESSION_NAME),
        "practice": {
            s.get("session_name"): s
            for s in weekend_sessions
            if s.get("session_type") == "Practice"
            and s.get("session_name") in PRACTICE_SESSION_NAMES
        },
        "sprint_weekend": is_sprint_format,
        "sprint": sprint,
        "sprint_qualifying": _pick(*SPRINT_QUALIFYING_SESSION_NAMES),
    }


def _best_lap_by_driver(laps: list[dict[str, Any]]) -> dict[int, float]:
    """Fastest valid lap time per driver number."""
    best: dict[int, float] = {}
    for lap in laps:
        t = lap.get("lap_duration")
        n = lap.get("driver_number")
        if t and n:
            best[n] = min(best.get(n, float("inf")), float(t))
    return best


def _long_run_pace(laps: list[dict[str, Any]]) -> dict[int, tuple[float, int]]:
    """Median 'race-simulation' lap time per driver (practice only).

    Keeps laps from lap 3 onward, excludes slow outliers relative to the
    driver's own practice best, and returns the median lap time plus the
    number of laps the estimate is based on (for the transparency views).
    """
    best = _best_lap_by_driver(laps)
    runs: dict[int, list[float]] = {}
    for lap in laps:
        n = lap.get("driver_number")
        t = lap.get("lap_duration")
        if not n or not t:
            continue
        if (lap.get("lap_number") or 0) < 3:
            continue
        driver_best = best.get(n)
        if not driver_best:
            continue
        if float(t) > driver_best * LONG_RUN_OUTLIER_FACTOR:
            continue
        runs.setdefault(n, []).append(float(t))
    return {
        n: (statistics.median(times), len(times))
        for n, times in runs.items()
        if len(times) >= 3
    }


def _deltas(values: dict[int, float]) -> dict[int, float]:
    """Converts absolute times into deltas (seconds, positive = slower)."""
    if not values:
        return {}
    reference = min(values.values())
    return {n: round(float(t) - reference, 3) for n, t in values.items()}


def driver_identity(driver: dict[str, Any]) -> Optional[str]:
    """Stable cross-season driver identity from an OpenF1 drivers row.

    Uses ``name_acronym`` (1:1 with ``full_name`` across 2023-2026 OpenF1
    data), falling back to the upper-cased ``full_name``. ``None`` when
    neither is present -- the caller must then drop the record.
    """
    acronym = (driver.get("name_acronym") or "").strip().upper()
    if acronym:
        return acronym
    full = " ".join(str(driver.get("full_name") or "").split()).upper()
    return full or None


def numeric_position(value: Any) -> Optional[int]:
    """Integer position, or ``None`` for missing/non-numeric values ("RT", "NC")."""
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _positions(rows: list[dict[str, Any]]) -> dict[int, int]:
    """driver_number -> position for rows that carry both.

    Non-numeric positions (OpenF1 reports e.g. ``"RT"`` in some qualifying
    classifications) are skipped: that driver is not covered by the source.
    """
    out: dict[int, int] = {}
    for r in rows:
        n, pos = r.get("driver_number"), r.get("position")
        if n is None or pos is None or isinstance(pos, bool):
            continue
        try:
            out[int(n)] = int(pos)
        except (TypeError, ValueError):
            continue
    return out


def select_grid_source(
    candidates: list[tuple[str, dict[int, int]]], field: set[int]
) -> tuple[dict[int, int], Optional[str]]:
    """Picks ONE grid source for the race (never mixes sources per driver).

    ``candidates`` are in preference order. The first one covering every
    driver of ``field`` wins; otherwise the one with the largest coverage
    (earlier candidates win ties). Returns ``({}, None)`` if all are empty.
    """
    best: tuple[dict[int, int], Optional[str]] = ({}, None)
    best_cover = 0
    for name, positions in candidates:
        cover = len(field & set(positions)) if field else len(positions)
        if positions and field and field <= set(positions):
            return {n: p for n, p in positions.items() if n in field}, name
        if cover > best_cover:
            best, best_cover = ({n: p for n, p in positions.items() if not field or n in field}, name), cover
    return best


async def _starting_grid(client: Any, quali_session_key: int) -> list[dict[str, Any]]:
    """Official starting grid (with penalties) from OpenF1, or ``[]``.

    OpenF1 keys ``starting_grid`` by the Qualifying session. The endpoint is
    queried through the client's generic cached ``get``; clients without it
    (e.g. test fakes) or any API error simply yield no grid.
    """
    getter = getattr(client, "get", None)
    if getter is None:
        return []
    try:
        return list(await getter("starting_grid", {"session_key": quali_session_key}) or [])
    except Exception:
        return []


def _weather_summary(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregates OpenF1 weather samples into a compact weekend context."""
    if not samples:
        return {"rain": False, "air_temp": None, "track_temp": None}
    air = [s["air_temperature"] for s in samples if s.get("air_temperature") is not None]
    track = [s["track_temperature"] for s in samples if s.get("track_temperature") is not None]
    rainfall = [bool(s.get("rainfall")) for s in samples]
    wet_share = sum(rainfall) / max(len(rainfall), 1)
    return {
        "rain": wet_share >= 0.5,
        "air_temp": round(statistics.mean(air), 1) if air else None,
        "track_temp": round(statistics.mean(track), 1) if track else None,
    }


async def build_weekend_features(
    client: OpenF1Client, race_session: dict[str, Any]
) -> dict[str, Any]:
    """Builds the full per-driver feature bundle for one Grand Prix weekend.

    Returns::

        {
            "context": {circuit, country, date, weather ...},
            "drivers": [{
                driver_number, name_acronym, full_name, team_name,
                team_colour, headshot_url,
                grid_position, quali_delta, practice_delta, long_run_delta,
                track_avg_finish, track_best, track_races,
                form_avg_finish, dnf_rate, data_quality,
            }, ...]
        }
    """
    weekend = await resolve_weekend(client, race_session["session_key"])

    anchor_session = (
        weekend.get("qualifying")
        or weekend.get("race")
        or race_session
    )

    raw_drivers = await client.get_drivers(anchor_session["session_key"])

    # --- Pace block -----------------------------------------------------
    quali_delta: dict[int, float] = {}
    practice_delta: dict[int, float] = {}
    long_run_delta: dict[int, float] = {}
    quali_lap_counts: dict[int, int] = {}
    practice_lap_counts: dict[int, int] = {}
    long_run_lap_counts: dict[int, int] = {}
    rain_flags: list[bool] = []
    air_temps: list[float] = []
    track_temps: list[float] = []

    quali_session = weekend.get("qualifying")
    if quali_session:
        quali_laps = await client.get_laps(quali_session["session_key"])
        quali_delta = _deltas(_best_lap_by_driver(quali_laps))
        for lap in quali_laps:
            n = lap.get("driver_number")
            if n and lap.get("lap_duration"):
                quali_lap_counts[n] = quali_lap_counts.get(n, 0) + 1

    for _, session in sorted((weekend.get("practice") or {}).items()):
        laps = await client.get_laps(session["session_key"])
        for n, delta in _deltas(_best_lap_by_driver(laps)).items():
            practice_delta[n] = min(practice_delta.get(n, float("inf")), delta)
        for lap in laps:
            n = lap.get("driver_number")
            if n and lap.get("lap_duration"):
                practice_lap_counts[n] = practice_lap_counts.get(n, 0) + 1
        runs = _long_run_pace(laps)
        session_min = min((t for t, _ in runs.values()), default=None)
        if session_min:
            for n, (t, lap_count) in runs.items():
                d = t - session_min
                long_run_delta[n] = min(long_run_delta.get(n, float("inf")), d)
                long_run_lap_counts[n] = max(long_run_lap_counts.get(n, 0), lap_count)

    # --- Weather context (pre-race sessions only) ------------------------
    # Point-in-time rule: the prediction is made before lights-out, so the
    # Sunday Race session's own weather is future information and must never
    # be read (it previously leaked into ``rain`` -- an ML feature and the
    # switch for the wet weight mode -- and into training rows). Only the
    # weekend's practice sessions and Grand Prix Qualifying are used. Sprint
    # and Sprint Qualifying would also be pre-race information, but are kept
    # out deliberately so a wet Sprint never flips the Grand Prix into wet
    # mode; on sprint weekends the weather therefore rests on FP1 + Quali.
    # ``rain`` is True when any of these sessions was majority-wet, so it
    # means "wet conditions observed this weekend before the race", not a
    # forecast of race-day rain. ``weather_samples`` / ``weather_sessions``
    # describe exactly the sessions aggregated here.
    weather_sample_count = 0
    weather_session_names: list[str] = []
    pre_race_weather_sessions = [
        *(s for _, s in sorted((weekend.get("practice") or {}).items())),
        quali_session,
    ]
    for session in pre_race_weather_sessions:
        if not session:
            continue
        try:
            weather = await client.get_weather(session["session_key"])
        except Exception:
            weather = []
        weather_sample_count += len(weather)
        if weather:
            weather_session_names.append(str(session.get("session_name")))
        summary = _weather_summary(weather)
        rain_flags.append(summary["rain"])
        if summary.get("air_temp") is not None:
            air_temps.append(summary["air_temp"])
        if summary.get("track_temp") is not None:
            track_temps.append(summary["track_temp"])

    # --- Grid ------------------------------------------------------------
    # One source per race, never mixed per driver (mixing can create
    # position collisions). Preference order, all known before the race:
    #   1. OpenF1 ``starting_grid`` (keyed by the Qualifying session): the
    #      official final grid incl. grid-drop penalties -- used only when it
    #      covers the whole field,
    #   2. the Qualifying classification (``grid_provisional``: penalties
    #      may still move drivers; typical before the grid is published),
    #   3. the fastest qualifying lap order.
    # The first source covering every driver wins; if none does, the source
    # with the largest coverage is used and uncovered drivers stay ``None``.
    field = {d.get("driver_number") for d in raw_drivers if d.get("driver_number") is not None}
    candidates: list[tuple[str, dict[int, int]]] = []
    if quali_session:
        candidates.append(
            ("starting_grid", _positions(await _starting_grid(client, quali_session["session_key"])))
        )
        try:
            quali_results = await client.get_results(quali_session["session_key"])
        except Exception:
            quali_results = []
        candidates.append(("qualifying_result", _positions(quali_results)))
    candidates.append(
        (
            "qualifying_lap_order",
            {n: rank for rank, (n, _) in enumerate(sorted(quali_delta.items(), key=lambda kv: kv[1]), start=1)},
        )
    )
    grid, grid_source_name = select_grid_source(candidates, field)

    # --- Driver identity for past sessions ------------------------------
    # OpenF1 driver numbers are NOT stable identities: they are reassigned
    # between seasons (e.g. #1 was VER 2023-25 and is NOR in 2026; #3 RIC ->
    # VER; #50 BEA -> HIR) and a reserve may race under another number.
    # History and form are therefore joined on the driver's identity
    # (``name_acronym``, 1:1 with ``full_name`` in OpenF1) resolved per past
    # session from that session's own drivers list. Results whose number
    # cannot be resolved for that session are dropped (never guessed).
    identity_cache: dict[int, dict[int, str]] = {}

    async def _identities(session_key: int) -> dict[int, str]:
        if session_key not in identity_cache:
            try:
                session_drivers = await client.get_drivers(session_key)
            except Exception:
                session_drivers = []
            identity_cache[session_key] = {
                int(x["driver_number"]): ident
                for x in session_drivers
                if x.get("driver_number") is not None and (ident := driver_identity(x)) is not None
            }
        return identity_cache[session_key]

    # --- Track history (up to previous 3 seasons) -------------------------
    history: dict[str, list[float]] = {}
    year = weekend.get("year") or 0
    for past_year in [y for y in range(year - 3, year) if y >= 2023]:
        try:
            past_sessions = await client.get_sessions(year=past_year)
        except Exception:
            continue
        for s in past_sessions:
            if s.get("circuit_short_name") != weekend.get("circuit_short_name"):
                continue
            if is_grand_prix_race(s) and not s.get("is_cancelled"):
                try:
                    race_results = await client.get_results(s["session_key"])
                except Exception:
                    race_results = []
                ids = await _identities(s["session_key"]) if race_results else {}
                for r in race_results:
                    pos = numeric_position(r.get("position"))
                    ident = ids.get(r.get("driver_number"))
                    if pos is None or ident is None:
                        continue
                    history.setdefault(ident, []).append(float(pos))

    # --- Recent form + DNF reliability (this season, before this race) ----
    # Grand Prix races only (Sprints excluded), strictly earlier by start time.
    # Without a race start time nothing can be proven "before", so form stays
    # empty (surfaced as None) rather than guessed from meeting_key order.
    form: dict[str, list[float]] = {}
    dnf_tally: dict[str, tuple[int, int]] = {}  # identity -> (dnfs, races)
    current_start = _parse_date((weekend.get("race") or race_session).get("date_start"))
    try:
        season_race_sessions: list[tuple[datetime, dict[str, Any]]] = []
        if current_start is not None:
            for s in await client.get_sessions(year=year):
                if not is_grand_prix_race(s) or s.get("is_cancelled"):
                    continue
                start = _parse_date(s.get("date_start"))
                if start is not None and start < current_start:
                    season_race_sessions.append((start, s))
        season_race_sessions.sort(key=lambda item: item[0])
        for _, s in season_race_sessions[-3:]:
            try:
                results = await client.get_results(s["session_key"])
            except Exception:
                continue
            ids = await _identities(s["session_key"]) if results else {}
            for r in results:
                ident = ids.get(r.get("driver_number"))
                pos = numeric_position(r.get("position"))
                if ident is None:
                    continue
                dnfs, races = dnf_tally.get(ident, (0, 0))
                dnf_tally[ident] = (
                    dnfs + (1 if r.get("dnf") else 0),
                    races + 1,
                )
                if pos is not None:
                    form.setdefault(ident, []).append(float(pos))
    except Exception as exc:
        # Surface as missing (None) rather than partially filled form.
        logger.warning(
            "Recent form/DNF unavailable for meeting %s: %r",
            weekend.get("meeting_key"),
            exc,
        )
        form = {}
        dnf_tally = {}

    # --- Assemble ---------------------------------------------------------
    practice_sessions = sorted((weekend.get("practice") or {}).keys())
    sprint_weekend = bool(weekend.get("sprint_weekend"))
    drivers: list[dict[str, Any]] = []
    for d in raw_drivers:
        n = d.get("driver_number")
        ident = driver_identity(d)
        finishes = history.get(ident, []) if ident else []
        recent = form.get(ident, []) if ident else []
        dnfs, races_run = dnf_tally.get(ident, (0, 0)) if ident else (0, 0)

        drivers.append(
            {
                "driver_number": n,
                "name_acronym": d.get("name_acronym", "UNK"),
                "full_name": d.get("full_name"),
                "team_name": d.get("team_name", "Independent"),
                "team_colour": (d.get("team_colour") or "#E10600")
                if (d.get("team_colour") or "").startswith("#")
                else f"#{d.get('team_colour') or 'E10600'}",
                "headshot_url": d.get("headshot_url"),
                "grid_position": grid.get(n),
                "quali_delta": quali_delta.get(n),
                "practice_delta": practice_delta.get(n),
                "long_run_delta": long_run_delta.get(n),
                "track_races": len(finishes),
                "track_avg_finish": round(statistics.mean(finishes), 2) if finishes else None,
                "track_best": min(finishes) if finishes else None,
                "form_avg_finish": round(statistics.mean(recent), 2) if recent else None,
                "dnf_rate": (dnfs / races_run) if races_run else None,
                "dnf_races": races_run,
                "data_quality": {
                    "quali_laps": quali_lap_counts.get(n, 0),
                    "practice_laps": practice_lap_counts.get(n, 0),
                    "longrun_laps": long_run_lap_counts.get(n, 0),
                    # Additive: sprint weekends only have Practice 1, so the
                    # practice/long-run pace rests on a single session.
                    "practice_session_count": len(practice_sessions),
                    "sprint_weekend": sprint_weekend,
                    # Lineage of grid_position (None when no grid is known).
                    "grid_source": grid_source_name if grid.get(n) is not None else None,
                },
            }
        )

    context = {
        "circuit": weekend.get("circuit_short_name"),
        "country": weekend.get("country_name"),
        "location": weekend.get("location"),
        "date": (weekend.get("race") or anchor_session).get("date_start"),
        "rain": any(rain_flags),
        "air_temp": round(statistics.mean(air_temps), 1) if air_temps else None,
        "track_temp": round(statistics.mean(track_temps), 1) if track_temps else None,
        "weather_samples": weather_sample_count,
        # Pre-race sessions that supplied weather samples (never the Race).
        "weather_sessions": weather_session_names,
        # Single grid source for the whole race (see select_grid_source);
        # provisional = not the official starting grid (penalties pending).
        "grid_source": grid_source_name,
        "grid_provisional": grid_source_name != "starting_grid",
        # Additive context (all optional fields of PredictionContext).
        "sprint_weekend": sprint_weekend,
        "practice_sessions": practice_sessions,
        "practice_note": (
            "Sprint weekend: practice pace is based on Practice 1 only."
            if sprint_weekend
            else None
        ),
    }
    return {"context": context, "drivers": drivers}
