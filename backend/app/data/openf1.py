"""OpenF1 API client module with local disk caching.

Provides an asynchronous client to fetch sessions, drivers, lap timings,
car telemetry, and track coordinates from api.openf1.org, persisting
responses locally as JSON to prevent redundant network round-trips.
"""

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional
import asyncio
import json
import os
import httpx

BASE_URL = "https://api.openf1.org/v1"
CACHE_DIR = Path(__file__).resolve().parent.parent.parent / "cache" / "openf1"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# --- Cache validity policy -------------------------------------------------
# The on-disk format is a plain JSON list; validity is decided from the file
# mtime (= the moment the response was stored) against the session calendar.
#
# A response for a session-scoped endpoint (anything keyed by ``session_key``)
# is only final once the session is over. Data fetched earlier is provisional
# (e.g. the pre-session entry list from ``drivers``) and must never be frozen.
SESSION_END_BUFFER = timedelta(minutes=30)  # final classification lags the flag
MISSING_END_ASSUMED = timedelta(hours=6)  # no date_end: assume start + 6h
UNKNOWN_SESSION_MIN_AGE = timedelta(days=7)  # session not in any known calendar
SESSIONS_TTL = timedelta(hours=6)  # calendar of the current/future seasons


class OpenF1Client:
    """Asynchronous client for OpenF1 API with persistent disk caching.

    Attributes:
        cache_enabled (bool): Whether local file caching is enabled.
        RETRY_DELAYS (tuple[float, ...]): Backoff seconds per retry attempt
            for transient OpenF1 responses (429 rate limit / 5xx).
    """

    RETRY_DELAYS: tuple[float, ...] = (0.5, 1.0, 2.0)

    def __init__(self, cache_enabled: bool = True) -> None:
        """Initializes the OpenF1 client.

        Args:
            cache_enabled: If True, responses are cached to disk in JSON format.
        """
        self.cache_enabled = cache_enabled
        # session_key -> (date_start, date_end), built lazily from sessions lists
        self._session_index: dict[int, tuple[Optional[datetime], Optional[datetime]]] = {}
        self._index_signature: Optional[tuple[Any, ...]] = None
        # Reused connection pool: avoids a fresh TLS handshake per request
        self._http: Optional[httpx.AsyncClient] = None

    def _get_http(self) -> httpx.AsyncClient:
        if self._http is None or self._http.is_closed:
            self._http = httpx.AsyncClient(timeout=30.0)
        return self._http

    def _get_cache_path(self, endpoint: str, params: dict[str, Any]) -> Path:
        """Generates a safe deterministic cache filepath for a given request.

        Args:
            endpoint: The API endpoint path (e.g. 'sessions', 'laps').
            params: Query parameter dictionary.

        Returns:
            Path object pointing to the cached JSON file.
        """
        param_str = "_".join(f"{k}={v}" for k, v in sorted(params.items()))
        safe_name = (
            f"{endpoint}_{param_str}"
            .replace("/", "_")
            .replace(":", "_")
            .replace(">", "gt")
            .replace("<", "lt")
        )
        # The name is built from request values: refuse anything that would
        # resolve outside the cache directory.
        base = os.path.normpath(str(CACHE_DIR))
        path = os.path.normpath(os.path.join(base, f"{safe_name}.json"))
        if not path.startswith(base + os.sep):
            raise ValueError("Cache path escapes the cache directory")
        return Path(path)

    # ------------------------------------------------------------------
    # Cache validity
    # ------------------------------------------------------------------

    @staticmethod
    def _now() -> datetime:
        """Current UTC time (single seam so tests can control the clock)."""
        return datetime.now(timezone.utc)

    @staticmethod
    def _parse_dt(value: Any) -> Optional[datetime]:
        if not isinstance(value, str) or not value:
            return None
        try:
            dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)

    def _index_sessions(self, sessions: list[dict[str, Any]]) -> None:
        for s in sessions:
            key = s.get("session_key")
            if isinstance(key, int):
                self._session_index[key] = (
                    self._parse_dt(s.get("date_start")),
                    self._parse_dt(s.get("date_end")),
                )

    def _session_window(
        self, session_key: int
    ) -> Optional[tuple[Optional[datetime], Optional[datetime]]]:
        """(date_start, date_end) of a session from cached sessions lists.

        Built from ``sessions_*.json`` files (no network). Rescanned only when
        the set/mtimes of those files changed, so lookups are O(1).
        """
        files = sorted(CACHE_DIR.glob("sessions_*.json"))
        signature = tuple((f.name, f.stat().st_mtime_ns) for f in files)
        if signature != self._index_signature:
            self._index_signature = signature
            for f in files:
                try:
                    with open(f, "r", encoding="utf-8") as fh:
                        data = json.load(fh)
                except Exception:
                    continue
                if isinstance(data, list):
                    self._index_sessions([x for x in data if isinstance(x, dict)])
        return self._session_index.get(session_key)

    @staticmethod
    def _session_key_of(params: dict[str, Any]) -> Optional[int]:
        try:
            return int(params["session_key"])
        except (KeyError, TypeError, ValueError):
            return None

    def _final_after(self, endpoint: str, params: dict[str, Any]) -> Optional[datetime]:
        """Instant from which a session-scoped response is final.

        Returns None for requests that are not session-scoped, and for sessions
        that are unknown to every cached calendar (handled by the caller).
        """
        key = self._session_key_of(params)
        if key is None:
            return None
        window = self._session_window(key)
        if window is None:
            return None
        start, end = window
        if end is None and start is not None:
            end = start + MISSING_END_ASSUMED
        if end is None:
            return None
        return end + SESSION_END_BUFFER

    def cache_is_valid(self, endpoint: str, params: Optional[dict[str, Any]] = None) -> bool:
        """True if a cache file exists AND may be trusted (not provisional/expired).

        Public so wrappers (e.g. a throttling client) can tell a real cache hit
        from a request that will go to the network.
        """
        params = params or {}
        path = self._get_cache_path(endpoint, params)
        if not self.cache_enabled:
            return False
        try:
            written = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
        except OSError:
            return False
        now = self._now()

        if endpoint == "sessions":
            year = params.get("year")
            try:
                year_i = int(year)
            except (TypeError, ValueError):
                year_i = None
            # A past season's calendar is final only if stored after that year ended.
            if year_i is not None and written >= datetime(year_i + 1, 1, 1, tzinfo=timezone.utc):
                return True
            return now - written < SESSIONS_TTL

        if self._session_key_of(params) is None:
            return True  # not session-scoped: permanent

        final_after = self._final_after(endpoint, params)
        if final_after is None:
            # Unknown session: cannot prove the file post-dates the session.
            return now - written >= UNKNOWN_SESSION_MIN_AGE
        return written >= final_after

    def _may_persist(self, endpoint: str, params: dict[str, Any], requested_at: datetime) -> bool:
        """Whether a response requested at ``requested_at`` is final enough to store."""
        if endpoint == "sessions" or self._session_key_of(params) is None:
            return True
        final_after = self._final_after(endpoint, params)
        if final_after is None:
            return True  # unknown session: stored, but distrusted for 7 days
        return requested_at >= final_after

    async def get(
        self, endpoint: str, params: Optional[dict[str, Any]] = None
    ) -> list[dict[str, Any]]:
        """Performs an HTTP GET request to OpenF1 with disk caching.

        Args:
            endpoint: OpenF1 API resource endpoint.
            params: Optional query parameters supporting comparison operators.

        Returns:
            Parsed JSON list response from OpenF1.

        Raises:
            httpx.HTTPStatusError: If the remote API returns an error response.
        """
        params = params or {}
        cache_file = self._get_cache_path(endpoint, params)

        # Check local cache first (only if it is not provisional/expired)
        if self.cache_enabled and self.cache_is_valid(endpoint, params):
            try:
                with open(cache_file, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass  # Fallback to remote request if cache read fails

        # Format query parameters: preserve unencoded comparison operators
        query_parts: list[str] = []
        for k, v in params.items():
            if any(op in k for op in [">=", "<=", ">", "<"]):
                query_parts.append(f"{k}{v}")
            else:
                query_parts.append(f"{k}={v}")

        query_str = f"?{'&'.join(query_parts)}" if query_parts else ""
        url = f"{BASE_URL}/{endpoint}{query_str}"

        # Session switches fire several OpenF1 requests in quick succession
        # (drivers, results, laps, location); their rate limiter answers with
        # 429 — retry transient responses with backoff instead of bubbling a
        # 500 to the frontend. Retry-After is honoured when present.
        requested_at = self._now()
        http = self._get_http()
        attempt = 0
        while True:
            try:
                resp = await http.get(url)
                resp.raise_for_status()
                break
            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code
                if status != 429 and status not in (500, 502, 503, 504):
                    raise
                if attempt >= len(self.RETRY_DELAYS):
                    raise
                retry_after = exc.response.headers.get("Retry-After")
                try:
                    delay = float(retry_after)
                except (TypeError, ValueError):
                    delay = self.RETRY_DELAYS[attempt]
                attempt += 1
                await asyncio.sleep(delay)
        data: list[dict[str, Any]] = resp.json()

        if endpoint == "sessions" and isinstance(data, list):
            self._index_sessions([x for x in data if isinstance(x, dict)])

        # Cache response locally. A response requested before the session was
        # final is returned but not stored (it would be frozen as provisional).
        # Atomic replace: readers never see a partial file; mtime = store time.
        if self.cache_enabled and data and self._may_persist(endpoint, params, requested_at):
            tmp = cache_file.with_name(cache_file.name + f".{os.getpid()}.tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f)
            os.replace(tmp, cache_file)

        return data

    async def get_sessions(self, year: int = 2024) -> list[dict[str, Any]]:
        """Retrieves all Grand Prix sessions for a given championship year."""
        return await self.get("sessions", {"year": year})

    async def get_drivers(self, session_key: int) -> list[dict[str, Any]]:
        """Retrieves all participating drivers for a specific session."""
        return await self.get("drivers", {"session_key": session_key})

    async def get_results(self, session_key: int) -> list[dict[str, Any]]:
        """Retrieves classified session results (position, DNF flags) for a session.

        Uses OpenF1's ``session_result`` endpoint — the plain ``results``
        endpoint returns an error payload and no per-driver classification.
        """
        return await self.get("session_result", {"session_key": session_key})

    async def get_laps(
        self, session_key: int, driver_number: Optional[int] = None
    ) -> list[dict[str, Any]]:
        """Retrieves lap timing records for a session, optionally filtered by driver."""
        params: dict[str, Any] = {"session_key": session_key}
        if driver_number is not None:
            params["driver_number"] = driver_number
        return await self.get("laps", params)

    async def get_weather(self, session_key: int) -> list[dict[str, Any]]:
        """Retrieves weather samples (air/track temperature, rainfall) for a session."""
        return await self.get("weather", {"session_key": session_key})

    async def get_stints(self, session_key: int) -> list[dict[str, Any]]:
        """Retrieves tyre stints (compound, lap range, tyre age at start) for a session."""
        return await self.get("stints", {"session_key": session_key})

    async def get_pit(self, session_key: int) -> list[dict[str, Any]]:
        """Retrieves pit-lane visits for a session.

        ``pit_duration`` is the time spent in the pit lane, not the race time
        lost by stopping. Red-flag periods show up as very long visits.
        """
        return await self.get("pit", {"session_key": session_key})

    async def get_race_control(self, session_key: int) -> list[dict[str, Any]]:
        """Retrieves race control messages (flags, safety cars, penalties) for a session."""
        return await self.get("race_control", {"session_key": session_key})

    async def get_driver_fastest_lap(
        self, session_key: int, driver_number: int
    ) -> Optional[dict[str, Any]]:
        """Retrieves the fastest valid lap and sector splits for a specific driver.

        Fetches all session laps once and caches them locally, filtering in memory
        to avoid redundant per-driver network round-trips.
        """
        all_laps = await self.get_laps(session_key)
        valid = [
            l
            for l in all_laps
            if l.get("driver_number") == driver_number
            and l.get("lap_duration")
            and l.get("date_start")
        ]
        if not valid:
            return None

        fastest = min(valid, key=lambda x: x["lap_duration"])
        return {
            "driver_number": driver_number,
            "lap_duration": fastest.get("lap_duration"),
            "duration_sector_1": fastest.get("duration_sector_1"),
            "duration_sector_2": fastest.get("duration_sector_2"),
            "duration_sector_3": fastest.get("duration_sector_3"),
            "compound": fastest.get("compound", "UNKNOWN"),
            "date_start": fastest.get("date_start"),
            "lap_number": fastest.get("lap_number"),
        }

    async def get_lap_telemetry(
        self, session_key: int, driver_number: int
    ) -> Optional[dict[str, Any]]:
        """Returns the raw car_data samples of the driver's fastest lap.

        Samples keep their own timestamps (seconds since lap start) and are
        neither interpolated nor smoothed. Brake is on/off in the source
        data, so it is exposed as a boolean.

        Returns:
            Dictionary with lap number, lap duration and chronological
            samples, or None when there is no lap or no usable car_data.
        """
        lap = await self.get_driver_fastest_lap(session_key, driver_number)
        if not lap:
            return None

        start_dt = datetime.fromisoformat(lap["date_start"])
        duration = float(lap["lap_duration"])
        fmt = "%Y-%m-%dT%H:%M:%S.%f"
        car = await self.get(
            "car_data",
            {
                "session_key": session_key,
                "driver_number": driver_number,
                "date>=": start_dt.strftime(fmt)[:-3],
                "date<=": (start_dt + timedelta(seconds=duration)).strftime(fmt)[:-3],
            },
        )

        samples: list[dict[str, Any]] = []
        last_t = -1.0
        for c in sorted(car, key=lambda q: q.get("date") or ""):
            if c.get("speed") is None or not c.get("date"):
                continue
            t = (datetime.fromisoformat(c["date"]) - start_dt).total_seconds()
            if t < 0 or t > duration or t <= last_t:
                continue
            last_t = t
            # OpenF1 emits out-of-range markers (e.g. 104): treat them as missing
            brake = c.get("brake")
            throttle = c.get("throttle")
            samples.append(
                {
                    "t": round(t, 3),
                    "speed": c["speed"],
                    "throttle": throttle if throttle is not None and 0 <= throttle <= 100 else None,
                    "brake": {0: False, 100: True}.get(brake),
                    "gear": c.get("n_gear"),
                }
            )

        if len(samples) < 2:
            return None

        return {
            "driver_number": driver_number,
            "lap_number": lap.get("lap_number"),
            "lap_duration": duration,
            "samples": samples,
        }

    async def get_driver_trajectory(
        self, session_key: int, driver_number: int
    ) -> Optional[dict[str, Any]]:
        """Builds the driver's real timestamped trajectory for their fastest lap.

        Fetches location telemetry strictly within the driver's fastest lap
        window and annotates each sample with the elapsed time since lap
        start (``t`` in seconds). Because samples are recorded at varying
        rates, consecutive points sit far apart on straights and densely in
        corners — replaying them against real time reproduces the driver's
        actual speed profile.

        Returns:
            Dictionary with lap duration and ordered trajectory points, or
            None when no location telemetry covers the lap.
        """
        fastest = await self.get_driver_fastest_lap(session_key, driver_number)
        if not fastest or not fastest.get("date_start") or not fastest.get("lap_duration"):
            return None

        start_dt = datetime.fromisoformat(fastest["date_start"])
        lap_duration = float(fastest["lap_duration"])

        s1_duration = fastest.get("duration_sector_1") or (lap_duration / 3.0)
        s2_duration = fastest.get("duration_sector_2") or (lap_duration / 3.0)
        s1_end = start_dt + timedelta(seconds=s1_duration)
        s2_end = s1_end + timedelta(seconds=s2_duration)

        def fmt(dt: datetime) -> str:
            return dt.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3]

        locs = await self.get(
            "location",
            {
                "session_key": session_key,
                "driver_number": driver_number,
                "date>=": fmt(start_dt),
                "date<=": fmt(start_dt + timedelta(seconds=lap_duration)),
            },
        )
        if not locs:
            return None

        # Real car telemetry (speed km/h, throttle 0-100 %, brake 0/100 at
        # ~3.7 Hz) for the exact same lap window. The HUD displays these
        # genuine FIA car-data values — speed is never estimated from
        # positional curvature, which was inaccurate.
        car = await self.get(
            "car_data",
            {
                "session_key": session_key,
                "driver_number": driver_number,
                "date>=": fmt(start_dt),
                "date<=": fmt(start_dt + timedelta(seconds=lap_duration)),
            },
        )
        car_sorted = sorted(car, key=lambda q: q.get("date") or "")

        def build_timeline(field: str) -> tuple[list[float], list[int]]:
            """Turns raw car_data samples into a strictly increasing
            (elapsed-time, value) timeline for one telemetry channel."""
            ts: list[float] = []
            vals: list[int] = []
            for c in car_sorted:
                v = c.get(field)
                if not isinstance(v, (int, float)):
                    continue
                try:
                    c_dt = datetime.fromisoformat(c["date"])
                except Exception:
                    continue
                t = max(0.0, min((c_dt - start_dt).total_seconds(), lap_duration))
                # Enforce strictly increasing timestamps, mirroring the
                # location samples so interpolation never sees a zero span
                if ts and t <= ts[-1]:
                    continue
                ts.append(t)
                vals.append(int(round(v)))
            return ts, vals

        def interp_timeline(ts: list[float], vals: list[int], t: float) -> Optional[int]:
            """Linearly interpolates a telemetry timeline at elapsed time t."""
            if not ts:
                return None
            if t <= ts[0]:
                return vals[0]
            if t >= ts[-1]:
                return vals[-1]
            lo, hi = 0, len(ts) - 1
            while lo < hi - 1:
                mid = (lo + hi) // 2
                if ts[mid] <= t:
                    lo = mid
                else:
                    hi = mid
            span = ts[hi] - ts[lo]
            f = (t - ts[lo]) / span if span > 0 else 0.0
            return int(round(vals[lo] + (vals[hi] - vals[lo]) * f))

        speed_ts, speed_vals = build_timeline("speed")
        throttle_ts, throttle_vals = build_timeline("throttle")
        brake_ts, brake_vals = build_timeline("brake")

        def speed_at(t: float) -> Optional[int]:
            return interp_timeline(speed_ts, speed_vals, t)

        def throttle_at(t: float) -> Optional[int]:
            return interp_timeline(throttle_ts, throttle_vals, t)

        def brake_at(t: float) -> Optional[int]:
            return interp_timeline(brake_ts, brake_vals, t)

        points: list[dict[str, Any]] = []
        last_t = -1.0
        for p in sorted(locs, key=lambda q: q.get("date") or ""):
            if p.get("x") == 0 and p.get("y") == 0:
                continue
            try:
                p_dt = datetime.fromisoformat(p["date"])
            except Exception:
                continue

            t = max(0.0, min((p_dt - start_dt).total_seconds(), lap_duration))
            # Enforce strictly increasing timestamps so binary-search playback
            # never interpolates against a zero or negative time span
            if t <= last_t:
                continue
            last_t = t

            if p_dt <= s1_end:
                sector = 1
            elif p_dt <= s2_end:
                sector = 2
            else:
                sector = 3

            points.append(
                {
                    "x": p["x"],
                    "y": p["y"],
                    "t": round(t, 4),
                    "sector": sector,
                    "speed": speed_at(t),
                    "throttle": throttle_at(t),
                    "brake": brake_at(t),
                }
            )

        if len(points) < 2:
            return None

        return {
            "driver_number": driver_number,
            "lap_duration": lap_duration,
            "points": points,
        }

    async def get_circuit_layout(
        self, session_key: int, driver_number: Optional[int] = None
    ) -> dict[str, Any]:
        """Extracts strictly bounded, closed circuit coordinates and sectors.

        Uses the fastest recorded lap, bounds the telemetry query to the exact
        lap duration to avoid pit-lane or slow-down deviations, and annotates
        points with sectors 1, 2, and 3.

        Args:
            session_key: Unique identifier for the F1 session.
            driver_number: Optional driver number preference.

        Returns:
            Dictionary containing normalized track points with sector tags,
            bounding box, and sector durations.
        """
        # Fetch valid reference laps with all sectors
        if driver_number is not None:
            laps = await self.get_laps(session_key, driver_number=driver_number)
            valid_laps = [
                l for l in laps if l.get("lap_duration") and l.get("date_start")
            ]
        else:
            valid_laps = []

        if not valid_laps:
            all_laps = await self.get_laps(session_key)
            valid_laps = [
                l for l in all_laps if l.get("lap_duration") and l.get("date_start")
            ]
            if not valid_laps:
                return {"points": [], "bounds": {}, "sectors": {}}

        fastest = min(valid_laps, key=lambda x: x["lap_duration"])
        ref_driver = fastest["driver_number"]
        lap_duration = fastest["lap_duration"]

        start_dt = datetime.fromisoformat(fastest["date_start"])
        end_dt = start_dt + timedelta(seconds=lap_duration)

        # Calculate exact sector boundaries
        s1_duration = fastest.get("duration_sector_1") or (lap_duration / 3.0)
        s2_duration = fastest.get("duration_sector_2") or (lap_duration / 3.0)
        s3_duration = (
            fastest.get("duration_sector_3")
            or (lap_duration - s1_duration - s2_duration)
        )

        s1_end = start_dt + timedelta(seconds=s1_duration)
        s2_end = s1_end + timedelta(seconds=s2_duration)

        start_str = start_dt.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3]
        end_str = end_dt.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3]

        # Query location strictly within the lap timeframe
        locs = await self.get(
            "location",
            {
                "session_key": session_key,
                "driver_number": ref_driver,
                "date>=": start_str,
                "date<=": end_str,
            },
        )

        if not locs:
            # Try to get location data without driver_number filter
            locs = await self.get(
                "location",
                {
                    "session_key": session_key,
                    "date>=": start_str,
                    "date<=": end_str,
                },
            )
            if not locs:
                return {"points": [], "bounds": {}, "sectors": {}}

        # Filter out static/zero points and annotate with sector ID
        raw_points: list[dict[str, Any]] = []
        for p in locs:
            if p.get("x") == 0 and p.get("y") == 0:
                continue

            try:
                p_dt = datetime.fromisoformat(p["date"])
            except Exception:
                p_dt = start_dt

            if p_dt <= s1_end:
                sector = 1
            elif p_dt <= s2_end:
                sector = 2
            else:
                sector = 3

            raw_points.append(
                {
                    "x": p["x"],
                    "y": p["y"],
                    "z": p.get("z", 0),
                    "sector": sector,
                    "date": p.get("date"),
                }
            )

        if len(raw_points) < 10:
            # Not enough points - try with a different driver
            all_drivers = await self.get_drivers(session_key)
            for driver in all_drivers:
                if driver.get("driver_number") == ref_driver:
                    continue
                driver_num = driver.get("driver_number")
                locs = await self.get(
                    "location",
                    {
                        "session_key": session_key,
                        "driver_number": driver_num,
                        "date>=": start_str,
                        "date<=": end_str,
                    },
                )
                if locs:
                    # Reprocess with new locs
                    new_points: list[dict[str, Any]] = []
                    for p in locs:
                        if p.get("x") == 0 and p.get("y") == 0:
                            continue
                        try:
                            p_dt = datetime.fromisoformat(p["date"])
                        except Exception:
                            p_dt = start_dt
                        if p_dt <= s1_end:
                            sector = 1
                        elif p_dt <= s2_end:
                            sector = 2
                        else:
                            sector = 3
                        new_points.append({
                            "x": p["x"],
                            "y": p["y"],
                            "z": p.get("z", 0),
                            "sector": sector,
                            "date": p.get("date"),
                        })
                    if len(new_points) >= 10:
                        raw_points = new_points
                        break
            
            if len(raw_points) < 10:
                return {"points": [], "bounds": {}, "sectors": {}}

        xs = [p["x"] for p in raw_points]
        ys = [p["y"] for p in raw_points]

        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        width = max_x - min_x or 1
        height = max_y - min_y or 1

        # Normalize coordinates into [0.0, 1.0] space
        normalized = [
            {
                "raw_x": p["x"],
                "raw_y": p["y"],
                "norm_x": round((p["x"] - min_x) / width, 5),
                "norm_y": round((p["y"] - min_y) / height, 5),
                "sector": p["sector"],
            }
            for p in raw_points
        ]

        return {
            "points": normalized,
            "driver_number": ref_driver,
            "lap_duration": lap_duration,
            "bounds": {
                "min_x": min_x,
                "max_x": max_x,
                "min_y": min_y,
                "max_y": max_y,
                "width": width,
                "height": height,
            },
            "sectors": {
                "sector_1": round(s1_duration, 3),
                "sector_2": round(s2_duration, 3),
                "sector_3": round(s3_duration, 3),
            },
        }
