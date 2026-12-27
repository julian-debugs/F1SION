"""F1SION REST API route handlers.

Defines endpoints for querying F1 sessions, track layouts, driver standings,
telemetry curves, and machine learning prediction inference.
"""

import asyncio
import dataclasses
import datetime
import logging
import os
import signal
from collections import OrderedDict
from typing import Any, Optional

import httpx
from fastapi import APIRouter, HTTPException, Query, Request

from app.config import (
    SHUTDOWN_HEADER,
    SHUTDOWN_HEADER_VALUE,
    allowed_origins,
    shutdown_enabled,
)
from app.data.openf1 import MISSING_END_ASSUMED, SESSION_END_BUFFER, OpenF1Client
from app.ml.features import build_weekend_features, resolve_weekend
from app.ml.predictor import predict_race
from app.ml.review import load_review
from app.ml.strategy import RaceModel, StrategyError, analyse_race, simulate_strategy
from app.models.schemas import (
    DriverLapResponse,
    DriverResponse,
    HealthResponse,
    LapTelemetryResponse,
    RacePredictionResponse,
    SeasonReviewResponse,
    SessionResponse,
    StrategyAnalysisResponse,
    StrategySimulateRequest,
    StrategySimulationResponse,
    TrackLayoutResponse,
    TrajectoryResponse,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["F1SION"])
client = OpenF1Client(cache_enabled=True)


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    description="Returns the operational status of the F1SION backend service.",
)
async def health_check() -> HealthResponse:
    """Verifies that the backend service is healthy and responsive."""
    return HealthResponse(status="ok", service="F1SION", shutdown_enabled=shutdown_enabled())


@router.get(
    "/sessions",
    response_model=list[SessionResponse],
    summary="List F1 sessions",
    description="Fetches and filters Grand Prix sessions for a given championship year.",
)
async def get_sessions(
    year: int = Query(2024, ge=1950, le=2030, description="Championship season year"),
    session_type: Optional[str] = Query(
        None, description="Optional session type filter (e.g. 'Race', 'Qualifying')"
    ),
) -> list[SessionResponse]:
    """Retrieves all sessions matching the provided year and session type filter."""
    try:
        raw_sessions = await client.get_sessions(year=year)
        sorted_sessions = sorted(raw_sessions, key=lambda s: s.get("date_start", ""))

        if session_type:
            sorted_sessions = [
                s for s in sorted_sessions if s.get("session_name") == session_type
            ]

        return [
            SessionResponse(
                session_key=s["session_key"],
                meeting_key=s["meeting_key"],
                year=s["year"],
                country_name=s.get("country_name", "Unknown"),
                location=s.get("location", "Unknown"),
                circuit_short_name=s.get("circuit_short_name", "Unknown"),
                session_name=s.get("session_name", "Unknown"),
                session_type=s.get("session_type", "Unknown"),
                date_start=s.get("date_start", ""),
                date_end=s.get("date_end", ""),
                gmt_offset=s.get("gmt_offset"),
                is_cancelled=s.get("is_cancelled"),
            )
            for s in sorted_sessions
        ]
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Failed to fetch sessions: {str(exc)}"
        ) from exc


@router.get(
    "/sessions/{session_key}/track",
    response_model=TrackLayoutResponse,
    summary="Get circuit layout",
    description="Extracts normalized X/Y track coordinates and boundaries for frontend rendering.",
)
async def get_track_layout(session_key: int) -> TrackLayoutResponse:
    """Extracts cleanly bounded track geometry and sectors for a specific session."""
    try:
        layout = await client.get_circuit_layout(session_key)
        if not layout or not layout.get("points"):
            raise HTTPException(
                status_code=404,
                detail=f"No track coordinates available for session key {session_key}.",
            )
        return TrackLayoutResponse(**layout)
    except HTTPException:
        raise
    except Exception as exc:
        # Return 404 for any error (no track data available) instead of 500
        raise HTTPException(
            status_code=404,
            detail=f"No track data available for session {session_key}: {str(exc)}"
        ) from exc


FALLBACK_TEAM_COLOUR = "#808080"
DEFAULT_TEAM_COLOUR = "#E10600"  # official F1 red, only when a known driver lacks a colour


def _hex_colour(colour: Optional[str], default: str) -> str:
    """Normalises an OpenF1 colour to ``#RRGGBB`` (adds the hash, applies ``default``)."""
    if not colour:
        return default
    return colour if colour.startswith("#") else f"#{colour}"


def _result_has_no_time(result: dict[str, Any]) -> bool:
    """True when a result row carries no classification or no timed lap."""
    if result.get("position") is None or result.get("dns"):
        return True
    duration = result.get("duration")
    # Qualifying: duration is [Q1, Q2, Q3]; all None means no time was set.
    return isinstance(duration, list) and all(v is None for v in duration)


async def _sibling_drivers(
    session_key: int, wanted: set[int]
) -> dict[int, dict[str, Any]]:
    """Looks up ``wanted`` driver numbers in other sessions of the same meeting.

    Uses the (disk-cached) session calendar and drivers lists. Best effort:
    any upstream failure just leaves the numbers unresolved.
    """
    found: dict[int, dict[str, Any]] = {}
    try:
        anchor: Optional[dict[str, Any]] = None
        calendars: list[dict[str, Any]] = []
        for year in range(datetime.date.today().year, 2022, -1):
            try:
                sessions = await client.get_sessions(year=year)
            except Exception:
                continue
            anchor = next((x for x in sessions if x.get("session_key") == session_key), None)
            if anchor:
                calendars = sessions
                break
        if not anchor:
            return found
        siblings = [
            x
            for x in calendars
            if x.get("meeting_key") == anchor.get("meeting_key")
            and x.get("session_key") != session_key
        ]
        # Closest in time first: same-day sessions share the most reliable roster.
        siblings.sort(key=lambda x: abs(_ts(x.get("date_start")) - _ts(anchor.get("date_start"))))
        for sibling in siblings:
            if not wanted - found.keys():
                break
            try:
                roster = await client.get_drivers(sibling["session_key"])
            except Exception:
                continue
            for d in roster:
                number = d.get("driver_number")
                if number in wanted and number not in found:
                    found[number] = d
    except Exception:
        pass
    return found


def _ts(value: Any) -> float:
    try:
        return datetime.datetime.fromisoformat(str(value)).timestamp()
    except ValueError:
        return 0.0


def _driver_entry(
    number: int,
    d: Optional[dict[str, Any]],
    result: Optional[dict[str, Any]],
) -> DriverResponse:
    """Builds a response entry; ``d`` None yields an explicit unknown-driver fallback."""
    if d is None:
        colour = FALLBACK_TEAM_COLOUR
        return DriverResponse(
            driver_number=number,
            broadcast_name=f"Driver #{number}",
            full_name=None,
            name_acronym=f"#{number}",
            team_name="Unknown",
            team_colour=colour,
            position=result.get("position") if result else None,
            no_classification=_result_has_no_time(result) if result else True,
        )
    return DriverResponse(
        driver_number=number,
        broadcast_name=d.get("broadcast_name", "UNKNOWN"),
        full_name=d.get("full_name"),
        name_acronym=d.get("name_acronym", "UNK"),
        team_name=d.get("team_name") or (result or {}).get("team_name", "Independent"),
        team_colour=_hex_colour(
            d.get("team_colour") or (result or {}).get("team_colour"), DEFAULT_TEAM_COLOUR
        ),
        headshot_url=d.get("headshot_url"),
        country_code=d.get("country_code"),
        position=result.get("position") if result else None,
        no_classification=_result_has_no_time(result) if result else True,
    )


@router.get(
    "/sessions/{session_key}/drivers",
    response_model=list[DriverResponse],
    summary="List session drivers",
    description=(
        "Retrieves drivers sorted by qualifying/race position with liveries and team "
        "identifiers. Every session_result row is returned: numbers missing from the "
        "session roster are resolved from sibling sessions of the meeting, else returned "
        "as an explicit 'Unknown' fallback. Roster drivers without a result (or without a "
        "time) have position null / no_classification true and come last."
    ),
)
async def get_drivers(session_key: int) -> list[DriverResponse]:
    """Retrieves all participating drivers sorted by position, with normalized team colors."""
    try:
        raw_drivers = await client.get_drivers(session_key)

        # Results may not exist (404 / empty) for some sessions; positions stay null then.
        try:
            results = await client.get_results(session_key)
        except Exception:
            results = []

        driver_map = {d.get("driver_number"): d for d in raw_drivers}

        # De-duplicate result rows by driver number, keep the first.
        result_rows: dict[int, dict[str, Any]] = {}
        for r in results:
            number = r.get("driver_number")
            if number is not None and number not in result_rows:
                result_rows[number] = r

        unknown = {n for n in result_rows if n not in driver_map}
        if unknown:
            driver_map.update(await _sibling_drivers(session_key, unknown))

        def _order(r: dict[str, Any]) -> tuple[int, int]:
            pos = r.get("position")
            return (0, pos) if pos is not None else (1, 0)

        # Classified rows first by position; position-less rows after them (stable).
        entries: list[DriverResponse] = [
            _driver_entry(number, driver_map.get(number), r)
            for number, r in sorted(result_rows.items(), key=lambda kv: _order(kv[1]))
        ]
        # Roster drivers without a result row: kept, last, never given a position.
        entries.extend(
            _driver_entry(d["driver_number"], d, None)
            for d in raw_drivers
            if d.get("driver_number") is not None and d["driver_number"] not in result_rows
        )
        return entries
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Failed to fetch drivers: {str(exc)}"
        ) from exc


@router.get(
    "/sessions/{session_key}/drivers/{driver_number}/lap",
    response_model=DriverLapResponse,
    summary="Get driver fastest lap",
    description="Retrieves the fastest lap and sector timing splits for a specific driver.",
)
async def get_driver_lap(session_key: int, driver_number: int) -> DriverLapResponse:
    """Retrieves fastest lap timings and sector splits for the specified driver."""
    try:
        lap = await client.get_driver_fastest_lap(session_key, driver_number)
        if not lap:
            raise HTTPException(
                status_code=404,
                detail=f"No valid lap found for driver {driver_number} in session {session_key}.",
            )
        return DriverLapResponse(**lap)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Failed to fetch driver lap: {str(exc)}"
        ) from exc


@router.get(
    "/sessions/{session_key}/drivers/{driver_number}/trajectory",
    response_model=TrajectoryResponse,
    summary="Get driver fastest-lap trajectory",
    description="Returns the driver's real timestamped position samples for their fastest lap, elapsed-time annotated for playback simulation.",
)
async def get_driver_trajectory(session_key: int, driver_number: int) -> TrajectoryResponse:
    """Retrieves the timestamped trajectory of the driver's fastest lap."""
    try:
        trajectory = await client.get_driver_trajectory(session_key, driver_number)
        if not trajectory or not trajectory.get("points"):
            raise HTTPException(
                status_code=404,
                detail=f"No trajectory data available for driver {driver_number} in session {session_key}.",
            )
        return TrajectoryResponse(**trajectory)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to fetch driver trajectory: {str(exc)}",
        ) from exc


async def _classified_best(session_key: int, driver_number: int) -> Optional[float]:
    """Best classified time of a driver, or None when results are unavailable."""
    try:
        results = await client.get_results(session_key)
    except Exception:
        return None
    row = next((r for r in results if r.get("driver_number") == driver_number), None)
    duration = row.get("duration") if row else None
    # Qualifying: [Q1, Q2, Q3]; other sessions: a single number
    values = duration if isinstance(duration, list) else [duration]
    times = [v for v in values if isinstance(v, (int, float))]
    return min(times) if times else None


@router.get(
    "/sessions/{session_key}/drivers/{driver_number}/telemetry",
    response_model=LapTelemetryResponse,
    summary="Get driver fastest-lap telemetry",
    description="Raw car_data samples (speed, throttle, brake, gear) of the driver's fastest lap.",
)
async def get_driver_telemetry(session_key: int, driver_number: int) -> LapTelemetryResponse:
    """Retrieves the unprocessed telemetry of the driver's fastest lap."""
    try:
        telemetry = await client.get_lap_telemetry(session_key, driver_number)
        if not telemetry:
            raise HTTPException(
                status_code=404,
                detail=f"No telemetry available for driver {driver_number} in session {session_key}.",
            )
        return LapTelemetryResponse(
            **telemetry,
            classified_best=await _classified_best(session_key, driver_number),
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Failed to fetch telemetry: {str(exc)}"
        ) from exc


@router.get(
    "/sessions/{session_key}/laps",
    summary="Get session laps",
    description="Retrieves raw lap records with sector durations and tyre compounds.",
)
async def get_laps(
    session_key: int,
    driver_number: Optional[int] = Query(None, description="Optional driver number filter"),
) -> list[dict[str, Any]]:
    """Retrieves lap records for the given session."""
    try:
        return await client.get_laps(session_key, driver_number=driver_number)
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Failed to fetch lap data: {str(exc)}"
        ) from exc


@router.get(
    "/predictions/race",
    response_model=RacePredictionResponse,
    summary="Predict a Grand Prix outcome",
    description=(
        "Builds weekend features (FP1–FP3 pace, long-run pace, qualifying, "
        "grid, track history, recent form, weather) and returns a predicted "
        "finishing order with Monte-Carlo win/podium/points probabilities. "
        "Accepts any session_key of the target weekend — the race session "
        "is resolved automatically. Uses the trained XGBoost artifact when "
        "available, otherwise the deterministic baseline."
    ),
)
async def predict_race_endpoint(
    session_key: int = Query(..., description="Any session_key of the Grand Prix weekend"),
) -> RacePredictionResponse:
    """Predicts the race outcome for the weekend containing ``session_key``."""
    try:
        try:
            weekend = await resolve_weekend(client, session_key)
        except ValueError as exc:
            raise HTTPException(
                status_code=404, detail=f"Unknown session_key {session_key}."
            ) from exc
        race_session = weekend.get("race")
        if not race_session:
            raise HTTPException(
                status_code=404,
                detail=await _no_race_detail(weekend),
            )
        features = await build_weekend_features(client, race_session)
        if not features.get("drivers"):
            raise HTTPException(
                status_code=404,
                detail="No driver data available for this weekend — prediction impossible.",
            )
        return RacePredictionResponse(**await predict_race(features))
    except HTTPException:
        raise
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=502,
            detail="OpenF1 is temporarily unavailable or rate-limiting; please retry shortly.",
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Failed to predict race: {str(exc)}"
        ) from exc


async def _no_race_detail(weekend: dict[str, Any]) -> str:
    """Explains why a weekend has no usable Race session (cancelled vs absent)."""
    meeting_key = weekend.get("meeting_key")
    try:
        sessions = await client.get_sessions(year=int(weekend.get("year") or 0))
    except Exception:
        sessions = []
    cancelled = any(
        s.get("meeting_key") == meeting_key
        and s.get("session_name") == "Race"
        and s.get("is_cancelled")
        for s in sessions
    )
    place = weekend.get("country_name") or f"meeting {meeting_key}"
    if cancelled:
        return f"The {place} Grand Prix was cancelled - there is no race to predict."
    return f"No Grand Prix race session found for meeting {meeting_key} (e.g. testing)."


@router.get(
    "/review/season",
    response_model=SeasonReviewResponse,
    summary="Backtest of a finished season",
    description=(
        "Model predictions next to the official results for every Grand Prix of a "
        "finished season. The predictions come from a model trained on earlier "
        "seasons only (a backtest, not what F1SION showed before each race). The "
        "artifact is generated locally by scripts/season_review.py."
    ),
)
async def get_season_review(
    year: int = Query(2026, ge=2023, le=2100, description="Championship season year"),
) -> SeasonReviewResponse:
    """Serves the stored season backtest, or 404 naming the script to run."""
    try:
        review = load_review(year)
        if review is not None:
            return SeasonReviewResponse(**review)
    except (OSError, ValueError):
        raise HTTPException(
            status_code=500,
            detail=f"The season review for {year} is unreadable. Generate it again with scripts/season_review.py.",
        ) from None
    if review is None:
        raise HTTPException(
            status_code=404,
            detail=(
                f"No season review for {year}. Generate it locally with "
                f"`cd backend && .venv/bin/python scripts/season_review.py --year {year}`."
            ),
        )


# --- Race-strategy simulator ------------------------------------------------

STRATEGY_YEAR = 2026
RACE_CACHE_SIZE = 8
OPENF1_CONCURRENCY = 2  # OpenF1 rate-limits bursts (429)
_race_models: "OrderedDict[int, RaceModel]" = OrderedDict()
# Only keys that passed _strategy_race get a lock, so this stays season-sized.
_race_locks: dict[int, asyncio.Lock] = {}


def _utcnow() -> datetime.datetime:
    return datetime.datetime.now(datetime.timezone.utc)


def _parse_utc(value: Any) -> Optional[datetime.datetime]:
    try:
        parsed = datetime.datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=datetime.timezone.utc)


async def _strategy_race(session_key: int) -> tuple[dict[str, Any], bool]:
    """Returns the finished race session and whether it was a sprint weekend.

    Raises:
        HTTPException: 404 when the session is not a finished, held 2026 Race.
    """
    sessions = await client.get_sessions(year=STRATEGY_YEAR)
    session = next((s for s in sessions if s.get("session_key") == session_key), None)
    if session is None:
        detail = f"Session {session_key} is not a {STRATEGY_YEAR} session. Only {STRATEGY_YEAR} races can be simulated."
    elif session.get("session_name") != "Race":
        detail = (
            f"Session {session_key} is a {session.get('session_name')} session. "
            "Only Grand Prix races can be simulated."
        )
    elif session.get("is_cancelled"):
        detail = "This race was cancelled, so there is nothing to simulate."
    else:
        end = _parse_utc(session.get("date_end"))
        start = _parse_utc(session.get("date_start"))
        if end is None and start is not None:
            end = start + MISSING_END_ASSUMED
        if end is not None and _utcnow() >= end + SESSION_END_BUFFER:
            sprint = any(
                s.get("meeting_key") == session.get("meeting_key") and s.get("session_name") == "Sprint"
                for s in sessions
            )
            return session, sprint
        detail = "This race has not finished yet."
    raise HTTPException(status_code=404, detail=detail)


async def _fetch_race_data(session_key: int) -> dict[str, list[dict[str, Any]]]:
    """Fetches the lists of one race. An OpenF1 404 yields an empty list."""
    limit = asyncio.Semaphore(OPENF1_CONCURRENCY)  # per call: binds to the running loop

    async def fetch(method: Any) -> list[dict[str, Any]]:
        async with limit:
            try:
                return await method(session_key)
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code == 404:
                    return []
                raise

    methods = {
        "laps": client.get_laps,
        "stints": client.get_stints,
        "pit": client.get_pit,
        "race_control": client.get_race_control,
        "results": client.get_results,
        "drivers": client.get_drivers,
    }
    rows = await asyncio.gather(*(fetch(m) for m in methods.values()))
    return dict(zip(methods, rows))


def _without_data(model: RaceModel, missing: list[str]) -> RaceModel:
    """Marks a model built from incomplete data as not simulatable."""
    reason = f"OpenF1 has no {', '.join(missing)} data for this race yet. Please try again later."
    drivers = [
        {**d, "editable": False, "editable_reason": reason, "note": None} for d in model.public["drivers"]
    ]
    public = {**model.public, "supported": False, "reason": reason, "drivers": drivers}
    return dataclasses.replace(model, public=public, supported=False, reason=reason)


async def _race_model(session_key: int) -> RaceModel:
    """Returns the analysed race, fitted at most once while it stays cached."""
    session, sprint = await _strategy_race(session_key)
    async with _race_locks.setdefault(session_key, asyncio.Lock()):
        model = _race_models.get(session_key)
        if model is not None:
            _race_models.move_to_end(session_key)
            return model
        data = await _fetch_race_data(session_key)
        if not data["results"]:
            raise HTTPException(
                status_code=404, detail="OpenF1 has no official result for this race yet."
            )
        model = await asyncio.to_thread(
            analyse_race,
            **data,
            is_sprint_weekend=sprint,
            circuit=session.get("circuit_short_name"),
        )
        missing = [name.replace("_", " ") for name, rows in data.items() if not rows]
        if missing:
            return _without_data(model, missing)  # provisional: never cached
        _race_models[session_key] = model
        while len(_race_models) > RACE_CACHE_SIZE:
            _race_models.popitem(last=False)
        return model


def _strategy_error(exc: Exception) -> HTTPException:
    """Maps failures of the strategy endpoints without leaking internals."""
    if isinstance(exc, StrategyError):
        return HTTPException(status_code=422, detail=str(exc))
    if isinstance(exc, httpx.HTTPError):
        return HTTPException(
            status_code=502,
            detail="OpenF1 is temporarily unavailable or rate-limiting; please retry shortly.",
        )
    logger.exception("Strategy request failed", exc_info=exc)
    return HTTPException(status_code=500, detail="The strategy simulator failed on this race.")


def _analysis_payload(session_key: int, model: RaceModel) -> dict[str, Any]:
    """Response body built from a copy; the cached model is never mutated."""
    public = model.to_dict()
    drivers = [
        {**d, "team_colour": _hex_colour(d["team_colour"], "") or None} for d in public["drivers"]
    ]
    return {**public, "session_key": session_key, "drivers": drivers}


@router.get(
    "/strategy/race",
    response_model=StrategyAnalysisResponse,
    summary="Analyse a race for strategy simulation",
    description=(
        "Actual stints, stops, safety cars and lap chart of a finished 2026 Grand Prix "
        "together with the tyre and pit-loss model fitted to it. Races the model cannot "
        "handle return 200 with supported=false and a reason."
    ),
)
async def get_strategy_race(
    session_key: int = Query(..., ge=1, description="session_key of a finished 2026 Race"),
) -> StrategyAnalysisResponse:
    """Serves the cached race analysis."""
    try:
        model = await _race_model(session_key)
        return StrategyAnalysisResponse(**_analysis_payload(session_key, model))
    except HTTPException:
        raise
    except Exception as exc:
        raise _strategy_error(exc) from exc


@router.post(
    "/strategy/simulate",
    response_model=StrategySimulationResponse,
    summary="Simulate hypothetical pit strategies",
    description=(
        "Replays a finished 2026 Grand Prix with new tyre strategies for any number of "
        "drivers. The response is a hypothetical scenario, not a result or a forecast. "
        "Strategies that cannot be simulated return 422 with a readable message."
    ),
)
async def post_strategy_simulate(request: StrategySimulateRequest) -> StrategySimulationResponse:
    """Runs one what-if scenario."""
    try:
        model = await _race_model(request.session_key)
        changes = [c.model_dump() for c in request.changes]
        result = await asyncio.to_thread(simulate_strategy, model, changes)
        return StrategySimulationResponse(session_key=request.session_key, **result)
    except HTTPException:
        raise
    except Exception as exc:
        raise _strategy_error(exc) from exc


_LOOPBACK_HOSTS = {"127.0.0.1", "::1", "::ffff:127.0.0.1"}


def _supervisor_pid() -> Optional[int]:
    """Parse F1SION_SUPERVISOR_PID; only plain PIDs > 1 are accepted."""
    raw = os.environ.get("F1SION_SUPERVISOR_PID", "").strip()
    if not raw.isdigit():
        return None
    pid = int(raw)
    return pid if pid > 1 else None


@router.post(
    "/shutdown",
    summary="Shutdown dev session",
    description=(
        "Stops the local F1SION dev session (backend and Vite). Disabled unless the "
        "server was started with F1SION_ALLOW_SHUTDOWN=1 (run_dev.sh does this). "
        "Requires a loopback client, header 'X-F1SION-Action: shutdown', and, if an "
        "Origin header is sent, an allowed origin. Returns 403 otherwise."
    ),
)
async def shutdown_service(request: Request) -> dict[str, str]:
    """Terminates the supervising dev session (or this process) after the response is sent.

    Threat model: the guard stops a *browser* from being tricked into shutting
    the server down (CSRF / DNS rebinding) via three layers: opt-in flag
    (F1SION_ALLOW_SHUTDOWN), a custom header (forces a CORS preflight that only
    allowed origins pass) and an Origin allow-list. It does NOT stop other local
    processes, which can set any header. The loopback check is weak behind the
    Vite dev proxy (the proxy connects from loopback for every request), and
    X-Forwarded-For is deliberately ignored/untrusted, so it must not be relied on.
    """
    if not shutdown_enabled():
        raise HTTPException(
            status_code=403,
            detail="Shutdown is disabled. Start the app with ./run_dev.sh to enable it.",
        )
    client_host = request.client.host if request.client else None
    if client_host not in _LOOPBACK_HOSTS:
        raise HTTPException(status_code=403, detail="Shutdown is only allowed from localhost.")
    if request.headers.get(SHUTDOWN_HEADER) != SHUTDOWN_HEADER_VALUE:
        raise HTTPException(
            status_code=403,
            detail=f"Missing required header '{SHUTDOWN_HEADER}: {SHUTDOWN_HEADER_VALUE}'.",
        )
    origin = request.headers.get("origin")
    if origin is not None and origin.rstrip("/") not in allowed_origins():
        raise HTTPException(status_code=403, detail="Origin not allowed.")

    async def _terminate() -> None:
        await asyncio.sleep(0.5)
        supervisor = _supervisor_pid()
        if supervisor is not None:
            try:
                # The supervisor's trap stops backend + Vite cleanly.
                os.kill(supervisor, signal.SIGTERM)
                return
            except OSError:
                pass  # supervisor gone: fall back to stopping the backend itself
        os.kill(os.getpid(), signal.SIGTERM)

    asyncio.create_task(_terminate())
    return {
        "status": "shutting_down",
        "message": "F1SION services shutting down cleanly.",
    }
