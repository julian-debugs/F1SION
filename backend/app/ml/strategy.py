"""Race-strategy what-if engine: tyre stints and pit stops of a finished race.

Everything this module returns is a HYPOTHETICAL SCENARIO anchored to an actual
result, never a result or a forecast. The module is pure: it takes the OpenF1
lists of one race and does no I/O.

Idea: a simulated lap is the real lap plus ``model(new tyre) - model(real
tyre)``. Per edited car the engine tracks one number, the cumulative time shift
against its real line-crossing times. A shift of zero is the real race, so an
unchanged strategy reproduces the official order by construction.

Conventions:

* A stop "on lap N" means lap N is the in-lap. The new tyres are used from lap
  N + 1, which is the out-lap. Valid stop laps are 1 to (driver's laps - 1).
* Tyre age on a lap is the number of laps the set had completed before it.
* Rivals keep their strategy, but a car that would have to drive through a
  shifted car needs a pass like everybody else and loses time until it has one.
  A car that never meets a shifted car keeps its real times exactly.

Entry points: :func:`analyse_race` (slow part, cache its result) and
:func:`simulate_strategy`. Invalid requests raise :class:`StrategyError`.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional

import numpy as np

CATEGORY = "hypothetical_scenario"
DRY_COMPOUNDS = ("SOFT", "MEDIUM", "HARD")
WET_COMPOUNDS = ("INTERMEDIATE", "WET")

# --- Rules (FIA 2026 Section B), edit here -----------------------------------
MIN_DRY_COMPOUNDS = 2  # B6.3.6
# Sets per driver and weekend (B6.2.4); sets used before the race are not known.
SET_ALLOCATION = {
    "standard": {"HARD": 2, "MEDIUM": 3, "SOFT": 8},
    "sprint": {"HARD": 2, "MEDIUM": 4, "SOFT": 6},
}
# circuit_short_name -> max laps per set, counting tyre_age_at_start and SC laps.
MAX_LAPS_PER_SET = {"Lusail": 27}

# --- Fit and usability -------------------------------------------------------
# Chosen after a first look at the 2026 fits, before the hold-out was scored.
CLEAN_LAP_WINDOW_S = 4.0  # laps further from the driver's median are not pace
FIRST_FIT_LAP = 3  # laps 1-2 are start and first-lap traffic
MIN_COMPOUND_LAPS = 50
MIN_COMPOUND_STINTS = 4
MIN_COMPOUND_DRIVERS = 3
MIN_DEGRADATION_LOW = 0.01  # s/lap: 5th percentile must exceed this
# Fuel/track trend and tyre age run in parallel unless drivers stop on different
# laps. This is the lap-number spread (laps) left after removing everything the
# tyre terms explain; below it the two effects cannot be told apart.
MIN_IDENTIFYING_SPREAD = 1.0
N_DRAWS = 200
STRATEGY_SEED = 2026  # fixed on purpose: reproducible responses
MAX_AGE_OVERRUN = 1.25  # refuse beyond 125 % of the oldest observed set

# --- Assumptions -------------------------------------------------------------
# Chance per green lap to pass a car less than PASS_RANGE_S ahead, against the
# modelled pace advantage (s/lap): (mean advantage of the bin, pass rate).
# Source: scripts/evaluate_strategy.py on the supported 2026 dry races, which
# also checks this constant and its leave-one-race-out versions. One average
# over all circuits, measured on the same races that are simulated.
PASS_RATE = (
    (-1.49, 0.011), (-0.58, 0.013), (-0.16, 0.037), (0.16, 0.073),
    (0.59, 0.193), (0.96, 0.329), (1.45, 0.605), (2.31, 0.796),
)
PASS_RANGE_S = 1.2
PASS_LEVEL = 0.5  # draw 0 (median parameters): passed once the accumulated chance gets here
FOLLOWING_GAP_S = 0.8  # cached 2026 data, circuit medians 0.66-0.92 s
SC_QUEUE_GAP_S = 0.5  # three measured restarts: 0.38, 0.45, 0.53 s
QUEUE_FORMED_GAP_S = 3.0  # median gap below this: the SC queue has formed
REAL_PASS_WINDOW = 5  # laps around a real on-track pass in which it may also happen
RIVAL_TROUBLE_S = 2.5  # rival this much slower than its own pace: no defence
# The same on a VSC lap, after removing the slowdown of the period. Normal laps
# in the 2026 data stay below 6 s, the one car in trouble had 27 s.
VSC_TROUBLE_S = 10.0
# Lap time of a car catching the SC queue, relative to its median green lap.
# Median of 24 laps in 5 dry 2026 races that ended more than 5 s short of it.
SC_CATCH_UP = 1.09
SC_REFERENCE_RANGE_S = 30.0  # an SC lap is copied only from cars crossing the line this close in time
MATCH_MAX_LAPS = 10  # a stop moved further than this is a new stop, stated assumption
MIN_NEUTRAL_STOPS = 3
MIN_GREEN_STOPS = 3
NORMAL_STOP_S = 8.0  # longer stationary time: repair or served penalty
NORMAL_LOSS_BAND_S = 10.0  # losses further from the median are not normal stops
# Fallback: SC/VSC loss as a share of the green loss. Median of the 11 supported
# 2026 races that measure it (0.41 to 0.87), checked by evaluate_strategy.py.
NEUTRAL_LOSS_RATIO = 0.591
VSC_ENDING_DELAY_S = 12.0  # "VSC ENDING" comes 10-15 s before green
TIMING_NOISE_S = 0.4  # OpenF1 lap start noise; ties inside it follow the result
CLOCK_JUMP_S = 2.0  # larger disagreement: one lap start time is wrong
RED_FLAG_LAP_S = 600.0


class StrategyError(ValueError):
    """A strategy that cannot be simulated. ``str(exc)`` is user-readable."""


@dataclass
class Stint:
    """One set of tyres on one car, laps inclusive."""

    compound: str
    lap_start: int
    lap_end: int
    age_at_start: int

    def age(self, lap: int) -> int:
        """Laps completed by the set before ``lap``."""
        return self.age_at_start + lap - self.lap_start


@dataclass
class Stop:
    """One real tyre change and the race time it cost."""

    lap: int
    status: str  # "green", "neutral" (SC/VSC) or "mixed"
    loss_in: Optional[float] = None
    loss_out: Optional[float] = None
    penalty_s: float = 0.0  # time penalty served here, part of the loss


@dataclass
class Window:
    """Safety car or VSC period in seconds on the race clock."""

    kind: str
    start: float
    end: float  # inf when the race ends neutralised
    lap_start: Optional[int] = None
    lap_end: Optional[int] = None
    slowdown: float = 0.0  # race time lost per second spent in the period

    def elapsed(self, t: np.ndarray) -> np.ndarray:
        """Seconds of the period that have passed at race time ``t``."""
        with np.errstate(invalid="ignore"):
            return np.clip(t, self.start, self.end) - self.start


@dataclass
class Car:
    """One driver's race as it happened."""

    number: int
    acronym: Optional[str]
    name: Optional[str]
    team: Optional[str]
    colour: Optional[str]
    position: Optional[int]
    laps: int
    status: str  # classified | classified_retired | retired | dns | dsq | not_classified
    stints: list[Stint] = field(default_factory=list)
    stops: list[Stop] = field(default_factory=list)
    pit_passages: list[int] = field(default_factory=list)
    pit_laps: list[int] = field(default_factory=list)  # every in-lap, also when tyre data are unusable
    tyre_issue: Optional[str] = None
    offset: float = 0.0  # official minus clock (time penalties)
    offset_source: Optional[str] = None
    lap_adjust: int = 0

    @property
    def running(self) -> bool:
        """Took the chequered flag and is classified."""
        return self.status == "classified"


@dataclass
class RaceModel:
    """Analysed race. ``public`` is the JSON payload, the rest feeds the simulator."""

    public: dict[str, Any]
    cars: list[Car]
    crossing: np.ndarray  # [car, lap], seconds, nan = not completed
    neutral: np.ndarray  # [car, lap] bool
    windows: list[Window]
    race_laps: int
    supported: bool
    reason: Optional[str]
    circuit: Optional[str]
    is_sprint: bool
    compounds: dict[str, dict[str, Any]]
    params: dict[str, tuple[np.ndarray, np.ndarray]]  # compound -> offset, degradation draws
    pace: np.ndarray  # [draw, car] driver level, nan = not fitted
    trouble: np.ndarray  # [car, lap] bool
    pit: np.ndarray  # [car, lap] bool, real in-laps and out-laps
    pit_loss: dict[str, Any]
    pit_samples: dict[str, np.ndarray]
    clean: "CleanLaps"  # laps used for the fit

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable analysis."""
        return self.public


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------


def _time(value: Any) -> Optional[float]:
    if not isinstance(value, str) or not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _num(value: Any) -> Optional[float]:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _status(row: dict[str, Any]) -> str:
    if row.get("dsq"):
        return "dsq"
    if row.get("dns"):
        return "dns"
    if row.get("position") is not None:
        return "classified_retired" if row.get("dnf") else "classified"
    return "retired" if row.get("dnf") else "not_classified"


def normalise_stints(
    rows: list[dict[str, Any]], out_laps: list[int], n_laps: int
) -> tuple[list[Stint], list[int], Optional[str]]:
    """Turns raw stint rows into real sets of tyres.

    OpenF1 quirks handled here: rows that start one lap before the out-lap,
    one set split over several rows after a pit-lane passage, and rows after
    the driver's last classified lap.

    Args:
        rows: Raw stint rows of one driver.
        out_laps: Pit-out laps (``is_pit_out_lap``) after lap 1.
        n_laps: Official number of completed laps.

    Returns:
        Stints, in-laps of pit-lane passages without a tyre change, and the
        reason why tyre data and pit-outs do not reconcile (else None).
    """
    rows = sorted(rows, key=lambda r: r.get("stint_number") or 0)
    if not rows:
        return [], [], "No tyre data for this driver."
    if any(r.get(k) is None for r in rows for k in ("compound", "lap_start", "lap_end", "tyre_age_at_start")):
        return [], [], "Tyre data for this driver is incomplete."
    free = sorted(o for o in out_laps if o <= n_laps)
    stints: list[Stint] = []
    passages: list[int] = []
    issue: Optional[str] = None
    raw_start = 0
    for row in rows:
        compound = str(row["compound"]).upper()
        start, age = int(row["lap_start"]), int(row["tyre_age_at_start"])
        if not stints:
            stints.append(Stint(compound, 1, n_laps, age))
            raw_start = start
            continue
        if start > n_laps:
            continue
        cur = stints[-1]
        out = next((o for o in (start, start + 1) if o in free), None)
        raw_age = cur.age_at_start + start - raw_start
        same_set = compound == cur.compound and age > 0 and abs(age - raw_age) <= 1
        if out is not None:
            free.remove(out)
        if same_set:
            if out is not None:
                passages.append(out - 1)
            continue
        if out is None or out <= cur.lap_start:
            issue = issue or f"Tyre change recorded at lap {start} has no matching pit stop."
            continue
        cur.lap_end = out - 1
        stints.append(Stint(compound, out, n_laps, age))
        raw_start = start
    if free and issue is None:
        issue = f"Pit stop on lap {free[0] - 1} has no matching tyre data."
    if issue is None and any(s.compound not in DRY_COMPOUNDS + WET_COMPOUNDS for s in stints):
        issue = "A tyre compound of this driver is unknown."
    return stints, passages, issue


def _windows(race_control: list[dict[str, Any]], t0: float, leader: np.ndarray, flag: float) -> list[Window]:
    """SC and VSC periods from race-control messages, on the race clock.

    "SAFETY CAR IN THIS LAP" ends at the leader's next line crossing. A period
    still open at the chequered flag has an infinite end.
    """
    out: list[Window] = []
    current: Optional[Window] = None
    messages = [(t - t0, (m.get("message") or "").upper()) for m in race_control if (t := _time(m.get("date"))) is not None]
    for t, text in sorted(messages):
        kind = "VSC" if re.search(r"\bVSC\b|VIRTUAL SAFETY CAR", text) else "SC" if "SAFETY CAR" in text else None
        if kind is None or t > flag:
            continue
        if "DEPLOYED" in text:
            if current is not None and current.kind != kind:
                current.end = t
                current = None
            if current is None:
                # A redeployment before the restart line continues the old period.
                if out and out[-1].kind == kind and out[-1].end >= t:
                    current = out[-1]
                    current.end = np.inf
                else:
                    current = Window(kind, t, np.inf)
                    out.append(current)
        elif current is not None and kind == "VSC" and current.kind == "VSC" and "ENDING" in text:
            current.end = t + VSC_ENDING_DELAY_S
            current = None
        elif current is not None and current.kind == "SC" and "IN THIS LAP" in text:
            later = leader[leader > t]
            current.end = float(later.min()) if len(later) else np.inf
            current = None
    for w in out:
        w.lap_start = int(np.sum(leader[1:] <= w.start)) + 1
        w.lap_end = min(int(np.sum(leader[1:] < w.end)) + 1, len(leader) - 1)
    return out


def _penalty_seconds(race_control: list[dict[str, Any]], number: int) -> tuple[float, bool]:
    """Unserved time penalties of a car and whether a post-race decision was open."""
    due = 0.0
    post_race = False
    for m in race_control:
        text = (m.get("message") or "").upper()
        hit = re.search(r"(\d+) SECOND TIME PENALTY FOR CAR (\d+)\b", text)
        if hit and int(hit.group(2)) == number:
            due += -float(hit.group(1)) if "PENALTY SERVED" in text else float(hit.group(1))
        if "INVESTIGATED AFTER THE RACE" in text and re.search(rf"\b{number} \(", text):
            post_race = True
    return max(due, 0.0), post_race


def _pit_visits(
    pit: list[dict[str, Any]], by_lap: dict[int, dict[int, dict[str, Any]]], laps: dict[int, int]
) -> dict[tuple[int, int], dict[str, Any]]:
    """Pit rows by (driver, in-lap).

    The lap number of a pit row can be wrong (Melbourne 2026 has whole blocks on
    laps 18 and 46) while its time stamp, the pit exit, is right. A row whose
    next lap is not an out-lap is moved to the out-lap its time stamp falls into
    and dropped when there is none. Without a time stamp it is kept as it is.
    """
    out: dict[tuple[int, int], dict[str, Any]] = {}
    moved: list[tuple[tuple[int, int], dict[str, Any]]] = []
    for row in pit:
        number, lap = row.get("driver_number"), row.get("lap_number")
        if number not in laps or lap is None:
            continue
        own, when = by_lap.get(number, {}), _time(row.get("date"))
        if own.get(lap + 1, {}).get("is_pit_out_lap") or lap >= laps[number] or when is None:
            out[number, int(lap)] = row
            continue
        begun = [n for n, l in own.items() if (t := _time(l.get("date_start"))) is not None and t <= when]
        if begun and own[max(begun)].get("is_pit_out_lap"):
            moved.append(((number, max(begun) - 1), row))
    for key, row in moved:
        out.setdefault(key, row)
    return out


def _served_penalties(cars: list[Car], crossing: np.ndarray, race_control: list[dict[str, Any]], t0: float) -> None:
    """Notes on each stop the time penalties served there.

    Race control reports a served penalty a few laps later, so it belongs to the
    last pit visit before the message.
    """
    for m in race_control:
        hit = re.search(r"PENALTY SERVED.*?(\d+) SECOND TIME PENALTY FOR CAR (\d+)\b", (m.get("message") or "").upper())
        when = _time(m.get("date"))
        if not hit or when is None:
            continue
        for i, car in enumerate(cars):
            if car.number != int(hit.group(2)):
                continue
            before = [l for l in car.pit_laps if l < crossing.shape[1] and crossing[i, l] < when - t0]
            for stop in car.stops:
                if before and stop.lap == max(before):
                    stop.penalty_s += float(hit.group(1))


def _finish(
    cross: np.ndarray, laps: np.ndarray, running: np.ndarray, race_laps: int, moved: np.ndarray, real_flag: Optional[float],
    adjust: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    """Applies the chequered flag to one set of crossing times ``[car, lap]``.

    The flag falls when the first car completes the distance; every other car
    stops at its next crossing. Laps that were never driven repeat the car's
    own last lap time and are reported as estimated. Such a lap never decides
    when the flag falls. ``adjust`` is the known difference between the official
    lap count and the clock.

    Returns:
        Completed laps, finish time per car, flag time, estimated-lap mask.
    """
    cross = cross.copy()
    done, estimated = laps.copy(), np.zeros(len(laps), dtype=bool)
    if race_laps < cross.shape[1]:
        for c in np.flatnonzero(running & (laps < race_laps)):
            last = cross[c, laps[c]] - cross[c, laps[c] - 1]
            extra = np.arange(1, race_laps - laps[c] + 1)
            cross[c, laps[c] + 1 : race_laps + 1] = cross[c, laps[c]] + extra * last
    flag = float(np.nanmin(np.where(running & (laps == race_laps), cross[:, race_laps], np.nan)))
    for c in np.flatnonzero(running):
        if real_flag is not None and not moved[c] and abs(flag - real_flag) < 1e-9:
            continue
        done[c] = min(1 + int(np.sum(cross[c, 1:race_laps] < flag)) + (0 if adjust is None else int(adjust[c])), race_laps)
        estimated[c] = done[c] > laps[c]
    return done, cross[np.arange(len(laps)), done], flag, estimated


def _official_offsets(cars: list[Car], times: np.ndarray, race_control: list[dict[str, Any]], results: dict[int, dict[str, Any]]) -> Optional[str]:
    """Sets the constant official-minus-clock offset of every classified car.

    Returns:
        None when laps and offsets reproduce the official order, else a reason.
    """
    order = sorted((i for i, c in enumerate(cars) if c.position is not None), key=lambda i: cars[i].position)
    if not order or cars[order[0]].position != 1:
        return "No official winner in the data."
    missing = [cars[i].acronym or str(cars[i].number) for i in order if not np.isfinite(times[i])]
    if missing:
        return f"Finish time cannot be rebuilt from the lap data for {', '.join(missing)}."
    winner = order[0]
    prev: Optional[int] = None
    for i in order:
        car = cars[i]
        gap = 0.0 if i == winner else _num(results[car.number].get("gap_to_leader"))
        penalty, open_case = _penalty_seconds(race_control, car.number)
        if gap is not None:
            car.offset = gap - (times[i] - times[winner])
            car.offset_source = "official_gap"
        elif car.running and penalty:
            car.offset, car.offset_source = penalty, "race_control"
        if prev is not None:
            ahead = cars[prev]
            if ahead.laps < car.laps:
                return "The official order does not follow completed laps."
            if ahead.laps == car.laps:
                short = times[prev] + ahead.offset - (times[i] + car.offset)
                if short >= 0 and gap is None:
                    # Lapped cars have no official gap: only small timing noise
                    # or a documented post-race case may close the difference.
                    if short < TIMING_NOISE_S:
                        car.offset += short + 0.001
                        car.offset_source = car.offset_source or "timing_noise"
                    else:
                        return_reason = (
                            f"The official order of {ahead.acronym or ahead.number} and "
                            f"{car.acronym or car.number} cannot be rebuilt from the timing data."
                        )
                        step = next((p for p in (5.0, 10.0, 15.0, 20.0, 30.0) if p > short), None)
                        if not open_case or step is None:
                            return return_reason
                        car.offset += step
                        car.offset_source = "inferred_post_race_penalty"
                elif short >= 0:
                    return "The official gaps contradict the official order."
        prev = i
    return None


# ---------------------------------------------------------------------------
# Tyre model
# ---------------------------------------------------------------------------


@dataclass
class CleanLaps:
    """Green-flag laps used for the fit, one entry per lap."""

    driver: np.ndarray
    lap: np.ndarray
    compound: np.ndarray
    age: np.ndarray
    seconds: np.ndarray
    stint: np.ndarray


def fit_huber(x: np.ndarray, y: np.ndarray, prior: np.ndarray, start: Optional[np.ndarray] = None, steps: int = 12) -> np.ndarray:
    """Huber regression by reweighted least squares with observation weights."""
    w = prior.copy()
    beta = np.zeros(x.shape[1]) if start is None else start
    ridge = 1e-8 * np.eye(x.shape[1])
    for step in range(steps):
        if step or start is not None:
            r = np.abs(y - x @ beta)
            scale = 1.4826 * np.median(r) + 1e-6
            w = prior * np.minimum(1.0, 1.345 * scale / np.maximum(r, 1e-9))
        beta = np.linalg.solve(x.T @ (x * w[:, None]) + ridge, x.T @ (w * y))
    return beta


def design_matrix(data: CleanLaps, drivers: list[int], compounds: list[str], tyres: bool = True) -> np.ndarray:
    """Columns: driver levels, lap, compound offsets (first is 0), compound ages."""
    cols = [(data.driver == d).astype(float) for d in drivers] + [data.lap.astype(float)]
    if tyres:
        cols += [(data.compound == c).astype(float) for c in compounds[1:]]
        cols += [(data.compound == c) * data.age.astype(float) for c in compounds]
    return np.column_stack(cols)


def _collect_clean_laps(cars: list[Car], durations: np.ndarray, neutral: np.ndarray) -> CleanLaps:
    rows: list[tuple[Any, ...]] = []
    stint_id = 0
    for i, car in enumerate(cars):
        if car.tyre_issue is not None or car.laps < 1:
            continue
        pit = {l for p in car.pit_laps for l in (p, p + 1)}
        cand = [
            (n, s, stint_id + k)
            for k, s in enumerate(car.stints)
            for n in range(max(s.lap_start, FIRST_FIT_LAP), s.lap_end + 1)
            if n not in pit and not neutral[i, n] and np.isfinite(durations[i, n]) and s.compound in DRY_COMPOUNDS
        ]
        stint_id += len(car.stints)
        if not cand:
            continue
        med = float(np.median([durations[i, n] for n, _, _ in cand]))
        rows += [
            (car.number, n, s.compound, s.age(n), durations[i, n], sid)
            for n, s, sid in cand
            if abs(durations[i, n] - med) <= CLEAN_LAP_WINDOW_S
        ]
    cols = list(zip(*rows)) if rows else [[]] * 6
    return CleanLaps(*(np.array(c) for c in cols))


def fit_tyres(data: CleanLaps, cars: list[Car], max_age: dict[str, int]) -> tuple[dict[str, Any], dict[str, Any], np.ndarray, dict[str, Any]]:
    """Fits the race and bootstraps it by stint.

    Stints get random exponential weights instead of being resampled, so no
    driver or compound ever vanishes from a draw.

    Returns:
        Compound summaries, parameter draws (index 0 is the point estimate),
        driver level draws and fit metadata.
    """
    pace = np.full((N_DRAWS + 1, len(cars)), np.nan)
    if len(data.lap) < MIN_COMPOUND_LAPS:
        return {}, {}, pace, {"laps_used": int(len(data.lap)), "lap_trend_s": None, "identifying_spread_laps": None, "residual_s": None}
    drivers = sorted(set(data.driver.tolist()))
    # The most used compound is the reference with offset 0.
    counts = {c: int(np.sum(data.compound == c)) for c in DRY_COMPOUNDS}
    compounds = sorted((c for c in DRY_COMPOUNDS if counts[c]), key=lambda c: -counts[c])
    x, y = design_matrix(data, drivers, compounds), data.seconds.astype(float)
    point = fit_huber(x, y, np.ones(len(y)))
    rng = np.random.default_rng(STRATEGY_SEED)
    ids = np.unique(data.stint, return_inverse=True)[1]
    weights = rng.exponential(1.0, (N_DRAWS, ids.max() + 1))
    beta = np.vstack([point] + [fit_huber(x, y, w[ids], point, 4) for w in weights])
    nd = len(drivers)
    index = {c.number: i for i, c in enumerate(cars)}
    for j, d in enumerate(drivers):
        pace[:, index[d]] = beta[:, j]
    others = np.delete(x, nd, axis=1)
    spread = float(np.std(x[:, nd] - others @ np.linalg.lstsq(others, x[:, nd], rcond=None)[0]))
    # Leave each driver out once: no single car may carry the result.
    without = np.vstack([fit_huber(x, y, (data.driver != d).astype(float), point, 4) for d in drivers])
    params: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    summary: dict[str, Any] = {}
    for j, c in enumerate(compounds):
        off = beta[:, nd + j] if j else np.zeros(len(beta))
        deg = beta[:, nd + len(compounds) + j]
        params[c] = (off, deg)
        mask = data.compound == c
        n_stints, n_drivers = len(set(data.stint[mask].tolist())), len(set(data.driver[mask].tolist()))
        low, high = np.percentile(deg[1:], [5, 95])
        reason = None
        if counts[c] < MIN_COMPOUND_LAPS or n_stints < MIN_COMPOUND_STINTS or n_drivers < MIN_COMPOUND_DRIVERS:
            reason = f"Too little {c} running: {counts[c]} clean laps in {n_stints} stints by {n_drivers} drivers."
        elif spread < MIN_IDENTIFYING_SPREAD:
            reason = f"{c} degradation cannot be separated from the fuel effect: nearly all drivers stopped at the same time."
        elif without[:, nd + len(compounds) + j].min() <= MIN_DEGRADATION_LOW < low:
            reason = f"{c} degradation depends on a single driver and is not reliable."
        elif low <= MIN_DEGRADATION_LOW:
            reason = f"{c} degradation is not measurable in this race (90% interval {low:+.3f} to {high:+.3f} s/lap)."
        limit = max_age[c]
        curve = []
        for age in range(0, int(limit * MAX_AGE_OVERRUN) + 1):
            values = off + deg * age
            p10, p90 = np.percentile(values[1:], [10, 90])
            curve.append(
                {"age": age, "delta_s": _r(values[0]), "p10": _r(p10), "p90": _r(p90), "extrapolated": age > limit}
            )
        summary[c] = {
            "compound": c,
            "usable": reason is None,
            "reason": reason,
            "is_reference": j == 0,
            "offset_s": _r(off[0]),
            "offset_low": _r(np.percentile(off[1:], 5)),
            "offset_high": _r(np.percentile(off[1:], 95)),
            "degradation_s_per_lap": _r(deg[0], 4),
            "degradation_low": _r(low, 4),
            "degradation_high": _r(high, 4),
            "clean_laps": counts[c],
            "stints": n_stints,
            "drivers": n_drivers,
            "max_observed_age": limit,
            "max_allowed_age": int(limit * MAX_AGE_OVERRUN),
            "curve": curve,
        }
    meta = {
        "laps_used": int(len(y)),
        "lap_trend_s": _r(point[nd], 4),
        "identifying_spread_laps": _r(spread, 2),
        "residual_s": _r(1.4826 * float(np.median(np.abs(y - x @ point)))),
    }
    return summary, params, pace, meta | {"_point_trend": float(point[nd])}


def _r(value: Any, digits: int = 3) -> Optional[float]:
    value = float(value)
    return round(value, digits) if np.isfinite(value) else None


def _tyre(params: dict[str, tuple[np.ndarray, np.ndarray]], compound: str, age: int) -> np.ndarray:
    off, deg = params[compound]
    return off + deg * age


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------


def _measure_pit_loss(
    cars: list[Car], crossing: np.ndarray, neutral: np.ndarray, windows: list[Window],
    params: dict[str, Any], pace: np.ndarray, trend: float, visits: dict[tuple[int, int], dict[str, Any]], pit: np.ndarray,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Race time lost per stop: in-lap plus out-lap minus what they would have been.

    Green stops compare with the driver's modelled clean laps. Stops touching an
    SC compare with the cars that stayed out on the same laps. For a VSC each
    car's delay is summed over all its laps in the period, because the period
    starts at a different point of the lap for every car.

    The median describes normal stops only (no repairs, served penalties, stops
    in the first two laps or just before a retirement). A single stop near an SC
    cannot be timed from its laps because the field is closing up, so its own
    loss is the race median plus its pit-lane time against the median one.
    """
    lap_time = np.diff(crossing, axis=1, prepend=np.nan)
    pit = pit[:, : crossing.shape[1]]
    clean = np.full(crossing.shape, np.nan)  # modelled green lap time
    for i, car in enumerate(cars):
        if car.tyre_issue is None:
            for s in car.stints:
                if s.compound in params:
                    for lap in range(s.lap_start, s.lap_end + 1):
                        clean[i, lap] = pace[0, i] + trend * lap + _tyre(params, s.compound, s.age(lap))[0]
    excess = lap_time - clean

    def in_window(w: Window) -> np.ndarray:
        with np.errstate(invalid="ignore"):
            hit = np.zeros(crossing.shape, dtype=bool)
            hit[:, 1:] = (crossing[:, 1:] > w.start) & (crossing[:, :-1] < w.end)
        return hit

    for w in windows:
        inside_s = np.zeros(crossing.shape)
        inside_s[:, 1:] = np.diff(w.elapsed(crossing), axis=1)
        use = (inside_s > 20) & ~pit & np.isfinite(excess)
        if use.sum() >= 5:
            w.slowdown = float(np.clip(np.median(excess[use] / inside_s[use]), 0.0, 0.7))

    samples: dict[str, list[tuple[float, float]]] = defaultdict(list)
    pending: list[tuple[Stop, float, bool]] = []
    near_sc: list[tuple[Stop, int]] = []

    def normal(car: Car, stop: Stop) -> bool:
        still = _num(visits.get((car.number, stop.lap), {}).get("stop_duration"))
        return not stop.penalty_s and stop.lap >= FIRST_FIT_LAP and (still is None or still <= NORMAL_STOP_S) and (car.running or stop.lap + 3 <= car.laps)

    for i, car in enumerate(cars):
        for stop in car.stops:
            n = stop.lap
            touched = [w for w in windows if in_window(w)[i, n] or in_window(w)[i, n + 1]]
            if touched and all(w.kind == "VSC" for w in touched):
                hit = in_window(touched[0]) if len(touched) == 1 else in_window(touched[0]) | in_window(touched[1])
                stayed = [float(excess[j, hit[j]].sum()) for j in range(len(cars)) if j != i and hit[j].any() and not pit[j, hit[j]].any() and cars[j].running]
                stayed = [v for v in stayed if np.isfinite(v)]
                own = hit[i].copy()
                own[n : n + 2] = True
                inside = any(w.start <= crossing[i, n] <= w.end for w in touched)
                stop.status = "neutral" if inside else "mixed"
                total = float(excess[i, own].sum())
                if len(stayed) >= 3 and np.isfinite(total):
                    pending.append((stop, total - float(np.median(stayed)), normal(car, stop)))
                continue
            if touched:
                near_sc.append((stop, car.number))
            slow = bool(neutral[i, n] or neutral[i, n + 1])
            inside = any(w.start <= crossing[i, n] <= w.end for w in windows)
            stop.status = "neutral" if inside else "mixed" if slow else "green"
            parts: list[float] = []
            for lap in (n, n + 1):
                if slow:
                    # Same lap number and also neutralised for the other car.
                    ok = ~pit[:, lap] & np.isfinite(lap_time[:, lap]) & (neutral[:, lap] == neutral[i, lap])
                    ref = float(np.median(lap_time[ok, lap])) if ok.sum() >= 3 else np.nan
                else:
                    ref = clean[i, lap]
                parts.append(float(lap_time[i, lap] - ref))
            if all(np.isfinite(parts)):
                stop.loss_in, stop.loss_out = parts
                if stop.status != "mixed" and normal(car, stop):
                    samples[stop.status].append((parts[0], parts[1]))
    share = 0.5
    if samples["green"]:
        both = np.array(samples["green"])
        share = float(np.clip(np.median(both[:, 0]) / np.median(both.sum(axis=1)), 0.0, 1.0))
    for stop, total, usual in pending:
        stop.loss_in, stop.loss_out = total * share, total * (1 - share)
        if stop.status == "neutral" and usual:
            samples["neutral"].append((stop.loss_in, stop.loss_out))
    green, slow_s = _normal_stops(samples["green"]), _normal_stops(samples["neutral"])
    out: dict[str, Any] = {
        "green_s": None, "green_stops": len(green), "neutral_s": None, "neutral_stops": len(slow_s), "neutral_source": None,
        "green_p10": None, "green_p90": None, "in_lap_share": None,
    }
    arrays: dict[str, np.ndarray] = {}
    if len(green) >= MIN_GREEN_STOPS:
        out["green_s"] = _r(np.median(green))
        out["green_p10"], out["green_p90"] = (_r(v) for v in np.percentile(green, [10, 90]))
        out["in_lap_share"] = _r(share)
        arrays["green"] = green
    if len(slow_s) >= MIN_NEUTRAL_STOPS:
        arrays["neutral"] = slow_s
        out["neutral_s"], out["neutral_source"] = _r(np.median(slow_s)), "measured"
    elif "green" in arrays:
        arrays["neutral"] = green * NEUTRAL_LOSS_RATIO
        out["neutral_s"] = _r(np.median(arrays["neutral"]))
        out["neutral_source"] = "assumed_share_of_green"
    lane = [v for row in visits.values() if (v := _num(row.get("pit_duration"))) is not None and v < RED_FLAG_LAP_S]
    for stop, number in near_sc:
        base = "neutral" if stop.status == "neutral" else "green"
        own = _num(visits.get((number, stop.lap), {}).get("pit_duration"))
        if base in arrays:
            total = float(np.median(arrays[base])) + (own - float(np.median(lane)) if own is not None else stop.penalty_s)
            stop.loss_in, stop.loss_out = total * share, total * (1 - share)
        else:
            stop.loss_in = stop.loss_out = None
    return out, arrays


def _normal_stops(parts: list[tuple[float, float]]) -> np.ndarray:
    """Total loss of the stops near the median, without failed or repair stops."""
    total = np.array([a + b for a, b in parts])
    return total[np.abs(total - np.median(total)) <= NORMAL_LOSS_BAND_S] if len(total) else total


def pass_probability(advantage: np.ndarray) -> np.ndarray:
    """Chance per lap to pass a car in range, constant beyond the outer bins."""
    x, rate = zip(*PASS_RATE)
    return np.interp(advantage, x, rate)


def _percent(advantage: float) -> str:
    return f"{100 * float(pass_probability(np.array(advantage))):.0f}%"


def _assumptions(pit_loss: dict[str, Any], sprint: bool, circuit: Optional[str]) -> list[dict[str, Any]]:
    """Every constant and simplification a user should know about."""
    sets = SET_ALLOCATION["sprint" if sprint else "standard"]
    rows = [
        ("rivals", "Rivals do not react. Safety cars and incidents stay as they happened.", None, "simplification"),
        ("rivals_held_up", "An unchanged car that meets a changed car it was not behind in reality needs the same chance to pass and loses time until then. It never becomes faster than in reality, except that it closes up again behind a safety car.", None, "simplification"),
        ("overtaking", f"A car that was not passed in reality can be passed with a chance per lap that grows with the pace advantage: {_percent(0.0)} at equal pace, {_percent(0.5)} at 0.5 s/lap, {_percent(1.0)} at 1.0 s/lap. This is one average over the supported 2026 dry races, not specific to this circuit, and it was measured on the same races that are simulated here.", None, "measured"),
        ("following_gap", "Gap kept behind a car that cannot be passed (s).", FOLLOWING_GAP_S, "cached 2026 races, circuit medians 0.66-0.92 s"),
        ("sc_queue_gap", "Gap to the car ahead in the safety-car queue (s).", SC_QUEUE_GAP_S, "3 measured restarts"),
        ("vsc", "Gaps under a virtual safety car are kept. This is approximate.", None, "simplification"),
        ("sc_catch_up", "Lap time of a car catching the safety-car queue, as a multiple of its own median green lap.", SC_CATCH_UP, "24 laps in 5 dry 2026 races"),
        ("served_penalties", "A time penalty served at a stop is still served when that stop is removed: at the next stop, or added to the finish time.", None, "rule"),
        ("repairs", "A removed stop gives back all the time it cost, including repairs or a slow tyre change. Damage that would have stayed on the car is not modelled.", None, "simplification"),
        ("moved_stops", "A stop moved by up to this many laps keeps its own delay and its set of tyres if the compound is the same. A stop moved further counts as a new, normal stop on new tyres.", MATCH_MAX_LAPS, "stated assumption"),
        ("degradation", "Degradation is linear. A sudden drop-off is not modelled, so long stints tend to look too good.", None, "simplification"),
        ("real_laps", "Real laps already contain traffic and tyre management. This cannot be removed completely.", None, "simplification"),
        ("fresh_tyres", "New stints start on fresh tyres. A set kept from the real race keeps its real age.", None, "simplification"),
        ("mandatory_compound", "Not checked: whether one of the compounds is the mandatory race compound named by the FIA.", None, "not_checked"),
        ("set_allocation", "Maximum sets per weekend (hard/medium/soft). Not checked: sets already used before the race.", f"{sets['HARD']}/{sets['MEDIUM']}/{sets['SOFT']}", "FIA 2026 Section B, B6.2.4"),
        ("two_compounds", "Minimum number of different dry compounds in the race.", MIN_DRY_COMPOUNDS, "FIA 2026 Section B, B6.3.6"),
    ]
    if circuit in MAX_LAPS_PER_SET:
        rows.append(("max_laps_per_set", "Maximum laps per set, including earlier use and safety-car laps.", MAX_LAPS_PER_SET[circuit], "event rule 2026"))
    if pit_loss["neutral_source"] == "assumed_share_of_green":
        rows.append(("neutral_pit_loss", "Too few safety-car stops in this race. Loss is taken as this share of the green-flag loss.", NEUTRAL_LOSS_RATIO, "median of 11 other 2026 races, range 0.41 to 0.87"))
    return [{"key": k, "text": t, "value": v, "evidence": e} for k, t, v, e in rows]


def _lap_chart(crossing: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Position and gap to the leader per completed lap, nan/0 where missing."""
    filled = np.where(np.isfinite(crossing), crossing, np.inf)
    rank = np.argsort(np.argsort(filled, axis=0, kind="stable"), axis=0) + 1
    gap = crossing - filled.min(axis=0)
    return np.where(np.isfinite(crossing), rank, 0), gap


def _series(crossing: np.ndarray, laps: np.ndarray, only: Optional[set[int]] = None) -> dict[int, list[dict[str, Any]]]:
    pos, gap = _lap_chart(crossing)
    return {
        i: [
            {"lap": n, "position": int(pos[i, n]) or None, "gap_to_leader_s": _r(gap[i, n])}
            for n in range(1, int(laps[i]) + 1)
        ]
        for i in range(len(crossing))
        if only is None or i in only
    }


def analyse_race(
    *,
    laps: list[dict[str, Any]],
    stints: list[dict[str, Any]],
    pit: list[dict[str, Any]],
    race_control: list[dict[str, Any]],
    results: list[dict[str, Any]],
    drivers: list[dict[str, Any]],
    is_sprint_weekend: bool,
    circuit: Optional[str] = None,
) -> RaceModel:
    """Analyses one finished race and fits its tyre model.

    Args:
        laps: OpenF1 ``laps`` rows of the race session.
        stints: OpenF1 ``stints`` rows.
        pit: OpenF1 ``pit`` rows (pit-lane and stationary time, red-flag visits).
        race_control: OpenF1 ``race_control`` rows.
        results: OpenF1 ``session_result`` rows.
        drivers: OpenF1 ``drivers`` rows.
        is_sprint_weekend: Selects the tyre-set allocation.
        circuit: ``circuit_short_name``, selects event-specific rules.

    Returns:
        The model. ``to_dict()`` is the payload; unsupported races are returned
        with ``supported`` False and a reason, not raised.
    """
    info = {d.get("driver_number"): d for d in drivers}
    by_result = {r["driver_number"]: r for r in results if r.get("driver_number") is not None}
    by_lap: dict[int, dict[int, dict[str, Any]]] = defaultdict(dict)
    for lap in laps:
        if lap.get("lap_number") is not None:
            by_lap[lap["driver_number"]][int(lap["lap_number"])] = lap
    by_stint: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in stints:
        by_stint[row["driver_number"]].append(row)

    cars: list[Car] = []
    for number, row in sorted(by_result.items(), key=lambda kv: (kv[1].get("position") or 99, -(kv[1].get("number_of_laps") or 0), kv[0])):
        d = info.get(number, {})
        cars.append(
            Car(number, d.get("name_acronym"), d.get("full_name"), d.get("team_name"), d.get("team_colour"),
                row.get("position"), int(row.get("number_of_laps") or 0), _status(row))
        )
    race_laps = max((c.laps for c in cars), default=0)
    starts = [t for d in by_lap.values() if 1 in d and (t := _time(d[1].get("date_start"))) is not None]
    t0 = min(starts) if starts else 0.0
    crossing = np.full((len(cars), race_laps + 1), np.nan)
    durations = np.full_like(crossing, np.nan)
    for i, car in enumerate(cars):
        own = by_lap.get(car.number, {})
        begin = {n: _time(l.get("date_start")) for n, l in own.items()}
        if car.laps and begin.get(1) is not None:
            crossing[i, 0] = begin[1] - t0
        for n in range(1, car.laps + 1):
            duration = _num(own.get(n, {}).get("lap_duration"))
            if duration is not None:
                durations[i, n] = duration
            # Two readings of the same moment: next lap's start and own start
            # plus duration. When a start time is off, the previous crossing
            # tells which reading to trust.
            after = begin[n + 1] - t0 if n < car.laps and begin.get(n + 1) is not None else None
            own_end = begin[n] + duration - t0 if begin.get(n) is not None and duration is not None else None
            readings = [v for v in (after, own_end) if v is not None]
            if len(readings) == 2 and abs(after - own_end) > CLOCK_JUMP_S and np.isfinite(crossing[i, n - 1]):
                chained = crossing[i, n - 1] + duration
                crossing[i, n] = min(readings, key=lambda v: abs(v - chained))
            elif readings:
                crossing[i, n] = readings[0]
        outs = sorted(n for n, l in own.items() if l.get("is_pit_out_lap") and 1 < n <= car.laps)
        car.stints, car.pit_passages, car.tyre_issue = normalise_stints(by_stint.get(car.number, []), outs, car.laps)
        if car.laps == 0:
            car.stints, car.tyre_issue = [], "The driver completed no lap."
        car.stops = [Stop(s.lap_start - 1, "green") for s in car.stints[1:]]
        car.pit_laps = [n - 1 for n in outs]

    lap_counts = np.array([c.laps for c in cars], dtype=int)
    running = np.array([c.running for c in cars], dtype=bool)
    visits = _pit_visits(pit, by_lap, {c.number: c.laps for c in cars})
    pit_mask = np.zeros((len(cars), race_laps + 2), dtype=bool)
    for i, car in enumerate(cars):
        car.pit_laps = sorted(set(car.pit_laps) | {l for (n, l) in visits if n == car.number and 1 <= l <= car.laps})
        for lap in car.pit_laps:
            pit_mask[i, lap : lap + 2] = True
    _served_penalties(cars, crossing, race_control, t0)
    reason: Optional[str] = None
    if not cars or race_laps < 2 or not starts or not running.any() or not np.isfinite(crossing[running, race_laps]).any():
        reason = "Lap timing for this race is incomplete."
    if reason is None:
        with np.errstate(all="ignore"):
            leader = np.array([np.nanmin(col) if np.isfinite(col).any() else np.nan for col in crossing.T])
        flag = float(np.nanmin(np.where(running, crossing[:, race_laps], np.nan)))
        windows = _windows(race_control, t0, leader, flag)
    else:
        windows, flag = [], np.inf

    long_stops: dict[int, set[int]] = defaultdict(set)
    for p in pit:
        if (_num(p.get("pit_duration")) or 0) > RED_FLAG_LAP_S:
            long_stops[p["lap_number"]].add(p["driver_number"])
    red = any("RED FLAG - RACE SUSPENDED" in (m.get("message") or "").upper() or m.get("flag") == "RED" for m in race_control)
    red = red or any(len(v) >= 3 for v in long_stops.values())
    wet = sorted({str(s.get("compound")).upper() for s in stints} & set(WET_COMPOUNDS))

    neutral = np.zeros(crossing.shape, dtype=bool)
    for w in windows:
        with np.errstate(invalid="ignore"):
            neutral[:, 1:] |= (crossing[:, 1:] > w.start) & ~(crossing[:, :-1] >= w.end) & np.isfinite(crossing[:, 1:])

    order_reason = reason
    if reason is None:
        real_laps, times, _, _ = _finish(crossing, lap_counts, running, race_laps, running, None)
        for i in np.flatnonzero(running):
            cars[i].lap_adjust = int(lap_counts[i] - real_laps[i])
        times = crossing[np.arange(len(cars)), lap_counts]
        order_reason = _official_offsets(cars, times, race_control, by_result)

    max_age = {c: 0 for c in DRY_COMPOUNDS}
    for car in cars:
        if car.tyre_issue is None:
            for s in car.stints:
                if s.compound in max_age:
                    max_age[s.compound] = max(max_age[s.compound], s.age(s.lap_end))
    clean = _collect_clean_laps(cars, durations, neutral)
    compounds, params, pace, meta = fit_tyres(clean, cars, max_age)
    trend = meta.pop("_point_trend", 0.0)
    pit_loss, pit_samples = _measure_pit_loss(cars, crossing, neutral, windows, params, pace, trend, visits, pit_mask)

    usable = [c for c, v in compounds.items() if v["usable"]]
    if red:
        reason = "The race was stopped by a red flag. Free tyre changes and the restart cannot be modelled."
    elif wet:
        reason = f"Wet-weather tyres were used ({', '.join(wet)}). The tyre model only covers dry races."
    elif order_reason:
        reason = order_reason
    elif len(usable) < 2:
        details = " ".join(v["reason"] for v in compounds.values() if v["reason"])
        reason = f"Fewer than two compounds have measurable tyre degradation. {details}".strip()
    elif pit_loss["green_s"] is None:
        reason = f"Only {pit_loss['green_stops']} normal green-flag pit stops. At least {MIN_GREEN_STOPS} are needed to measure the pit loss."

    trouble = np.zeros(crossing.shape, dtype=bool)
    slowed, under_sc = np.zeros(crossing.shape), np.zeros(crossing.shape, dtype=bool)
    for w in windows:
        inside = np.diff(w.elapsed(crossing), axis=1, prepend=np.nan)
        slowed += w.slowdown * np.nan_to_num(inside)
        under_sc |= (w.kind == "SC") & (np.nan_to_num(inside) > 0)
    lap_time = np.diff(crossing, axis=1, prepend=np.nan)
    for i, car in enumerate(cars):
        if car.tyre_issue is None and np.isfinite(pace[0, i]):
            for s in car.stints:
                if s.compound in params:
                    n = np.arange(s.lap_start, s.lap_end + 1)
                    off, deg = params[s.compound][0][0], params[s.compound][1][0]
                    model = pace[0, i] + trend * n + off + deg * (s.age_at_start + n - s.lap_start)
                    with np.errstate(invalid="ignore"):
                        # Lap times in an SC queue differ too much to tell.
                        limit = np.where(neutral[i, n], VSC_TROUBLE_S, RIVAL_TROUBLE_S)
                        trouble[i, n] = (lap_time[i, n] - model - slowed[i, n] > limit) & ~under_sc[i, n]

    chart = _series(crossing, lap_counts)
    rows = []
    for i, car in enumerate(cars):
        why = reason
        if why is None:
            if car.status in ("classified_retired", "retired"):
                why = "Retired. Retirements stay as they happened."
            elif not car.running:
                why = {"dns": "Did not start.", "dsq": "Disqualified."}.get(car.status, "Not classified.")
            elif car.tyre_issue:
                why = car.tyre_issue
            elif not np.isfinite(crossing[i, 1:car.laps + 1]).all():
                why = "Lap timing for this driver is incomplete."
        blocked = sorted({s.compound for s in car.stints} - set(usable))
        rows.append(
            {
                "driver_number": car.number, "name_acronym": car.acronym, "full_name": car.name,
                "team_name": car.team, "team_colour": car.colour,
                "real_position": car.position, "status": car.status, "laps_completed": car.laps,
                "editable": why is None, "editable_reason": why,
                "note": f"Laps on {', '.join(blocked)} cannot be changed: degradation is not measurable." if why is None and blocked else None,
                "stints": [_stint_dict(s) for s in car.stints] if car.tyre_issue is None else [],
                "stops": [
                    {"lap": s.lap, "status": s.status, "compound": car.stints[k + 1].compound,
                     "time_lost_s": None if s.loss_in is None else _r(s.loss_in + s.loss_out)}
                    for k, s in enumerate(car.stops)
                ] if car.tyre_issue is None else [],
                "pit_lane_passages": car.pit_passages,
                "time_correction_s": _r(car.offset) if car.offset_source not in (None, "timing_noise") and abs(car.offset) >= 1 else None,
                "time_correction_source": car.offset_source if car.offset_source not in (None, "timing_noise") and abs(car.offset) >= 1 else None,
                "laps": chart[i],
            }
        )
    public = {
        "category": "actual_result_with_fitted_model",
        "supported": reason is None,
        "reason": reason,
        "race_laps": race_laps,
        "is_sprint_weekend": is_sprint_weekend,
        "neutralisations": [
            {"type": w.kind, "lap_start": w.lap_start, "lap_end": w.lap_end, "until_finish": not np.isfinite(w.end)} for w in windows
        ],
        "compounds": [compounds[c] for c in DRY_COMPOUNDS if c in compounds],
        "fit": meta,
        "pit_loss": pit_loss,
        "assumptions": _assumptions(pit_loss, is_sprint_weekend, circuit),
        "drivers": rows,
    }
    return RaceModel(
        public, cars, crossing, neutral, windows, race_laps, reason is None, reason, circuit, is_sprint_weekend,
        compounds, params, pace, trouble, pit_mask, pit_loss, pit_samples, clean,
    )


def _stint_dict(s: Stint) -> dict[str, Any]:
    return {"compound": s.compound, "lap_start": s.lap_start, "lap_end": s.lap_end, "tyre_age_at_start": s.age_at_start}


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------


@dataclass
class Plan:
    """A validated new strategy for one car."""

    car: int
    stints: list[Stint]
    matched: list[Optional[int]]  # per new stop: index of the real stop it replaces
    noop: bool
    owed: float = 0.0  # served penalty without a later stop, added at the finish


def _match_stops(new_laps: list[int], real_laps: list[int]) -> list[Optional[int]]:
    """Pairs new with real stops, in order, by the smallest total lap distance.

    A stop on a real stop lap always is that stop. Between those fixed pairs the
    order is kept and no pair is further apart than ``MATCH_MAX_LAPS``.
    """
    match: list[Optional[int]] = [real_laps.index(l) if l in real_laps else None for l in new_laps]
    fixed = [(-1, -1)] + [(k, m) for k, m in enumerate(match) if m is not None] + [(len(new_laps), len(real_laps))]
    alone = (MATCH_MAX_LAPS + 0.5) / 2  # cost of an unpaired stop
    for (k0, m0), (k1, m1) in zip(fixed, fixed[1:]):
        news, olds = list(range(k0 + 1, k1)), list(range(m0 + 1, m1))
        # best[a][b]: cost and pairs for the first a new and b real stops.
        best: list[list[tuple[float, list[tuple[int, int]]]]] = [[(alone * b, []) for b in range(len(olds) + 1)]]
        for a, k in enumerate(news, 1):
            line = [(alone * a, [])]
            for b, m in enumerate(olds, 1):
                pair = best[a - 1][b - 1]
                line.append(min(
                    (pair[0] + abs(new_laps[k] - real_laps[m]), pair[1] + [(k, m)]),
                    (best[a - 1][b][0] + alone, best[a - 1][b][1]),
                    (line[b - 1][0] + alone, line[b - 1][1]),
                    key=lambda option: option[0],
                ))
            best.append(line)
        for k, m in best[-1][-1][1]:
            match[k] = m
    return match


def check_rules(who: str, stints: list[Stint], is_sprint: bool, circuit: Optional[str]) -> None:
    """Raises :class:`StrategyError` when a strategy breaks the rule table."""
    if len({s.compound for s in stints}) < MIN_DRY_COMPOUNDS:
        raise StrategyError(f"{who}: at least {MIN_DRY_COMPOUNDS} different dry compounds are mandatory.")
    allowed = SET_ALLOCATION["sprint" if is_sprint else "standard"]
    for c in DRY_COMPOUNDS:
        # A used set that goes back on is not a second set.
        used = sum(
            s.compound == c and not (s.age_at_start > 0 and any(e.compound == c and e.age(e.lap_end) + 1 == s.age_at_start for e in stints[:k]))
            for k, s in enumerate(stints)
        )
        if used > allowed[c]:
            raise StrategyError(f"{who}: {used} sets of {c} planned, but only {allowed[c]} are allocated for the weekend.")
    limit = MAX_LAPS_PER_SET.get(circuit or "")
    for s in stints:
        total = s.age(s.lap_end) + 1
        if limit is not None and total > limit:
            raise StrategyError(f"{who}: {s.compound} from lap {s.lap_start} would run {total} laps. The limit here is {limit} laps per set.")


def _plan(model: RaceModel, change: dict[str, Any], warnings: list[dict[str, Any]]) -> Plan:
    """Validates one change against data limits and rules."""
    number = change.get("driver_number")
    index = next((i for i, c in enumerate(model.cars) if c.number == number), None)
    if index is None:
        raise StrategyError(f"Driver {number} did not take part in this race.")
    car = model.cars[index]
    who = car.acronym or f"Car {car.number}"
    row = model.public["drivers"][index]
    if not row["editable"]:
        raise StrategyError(f"{who} cannot be edited: {row['editable_reason']}")

    start = str(change.get("start_compound") or "").upper()
    stops = [(s.get("lap"), str(s.get("compound") or "").upper()) for s in change.get("stops") or []]
    for c in [start] + [c for _, c in stops]:
        if c not in DRY_COMPOUNDS:
            raise StrategyError(f"{who}: '{c or 'none'}' is not a dry compound (SOFT, MEDIUM, HARD).")
    lap_list = [l for l, _ in stops]
    if any(not isinstance(l, int) or isinstance(l, bool) for l in lap_list):
        raise StrategyError(f"{who}: every stop needs a whole lap number.")
    if any(b <= a for a, b in zip(lap_list, lap_list[1:])):
        raise StrategyError(f"{who}: stop laps must be in ascending order without duplicates.")
    if any(l < 1 or l >= car.laps for l in lap_list):
        raise StrategyError(f"{who}: stops must be between lap 1 and lap {car.laps - 1}.")

    real = [(s.lap, car.stints[k + 1].compound) for k, s in enumerate(car.stops)]
    if start == car.stints[0].compound and stops == real:
        return Plan(index, car.stints, list(range(len(real))), True)

    matched = _match_stops(lap_list, [l for l, _ in real])
    bounds = [1] + [l + 1 for l in lap_list] + [car.laps + 1]
    stints = []
    for k, c in enumerate([start] + [c for _, c in stops]):
        source: Optional[Stint] = car.stints[0] if k == 0 else None
        if k and matched[k - 1] is not None:
            source = car.stints[matched[k - 1] + 1]
        age = source.age_at_start if source is not None and source.compound == c else 0
        stints.append(Stint(c, bounds[k], bounds[k + 1] - 1, age))

    check_rules(who, stints, model.is_sprint, model.circuit)

    changed: set[str] = set()
    for lap in range(1, car.laps + 1):
        old, new = _stint_at(car.stints, lap), _stint_at(stints, lap)
        if (old.compound, old.age(lap)) != (new.compound, new.age(lap)):
            changed |= {old.compound, new.compound}
    for c in sorted(changed):
        if c not in model.compounds:
            raise StrategyError(f"{who}: {c} was not used enough in this race to simulate it.")
        if not model.compounds[c]["usable"]:
            raise StrategyError(f"{who}: this strategy changes laps on {c}. {model.compounds[c]['reason']}")
    for s in stints:
        if s.compound not in changed:
            continue
        oldest, seen = s.age(s.lap_end), model.compounds[s.compound]["max_observed_age"]
        if oldest > seen * MAX_AGE_OVERRUN:
            raise StrategyError(
                f"{who}: {s.compound} would reach {oldest} laps of age. The oldest set in this race had {seen}, and the model is not valid beyond {int(seen * MAX_AGE_OVERRUN)}."
            )
        if oldest > seen:
            warnings.append(
                {"code": "tyre_age_extrapolated", "driver_number": car.number,
                 "message": f"{who}: {s.compound} reaches {oldest} laps of age. The oldest set in this race had {seen}, so this is extrapolated."}
            )
    for k, stop in enumerate(car.stops):
        if stop.loss_in is None and (k not in matched or lap_list[matched.index(k)] != stop.lap):
            raise StrategyError(f"{who}: the time lost at the real stop on lap {stop.lap} is not measurable, so it cannot be moved or removed.")
    return Plan(index, stints, matched, False)


def _stint_at(stints: list[Stint], lap: int) -> Stint:
    return next(s for s in stints if s.lap_start <= lap <= s.lap_end)


def _deltas(model: RaceModel, plan: Plan) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lap-time changes of one plan per draw and lap.

    Random numbers depend on the driver and the stop only, so editing another
    driver never changes them. Sets ``plan.owed`` when a served penalty has no
    later stop to be served at.

    Returns:
        ``fixed`` (tyres and removed stops) plus the added stop time if the
        stop happens under green or under SC/VSC, each ``[draw, lap]``.
    """
    car, draws = model.cars[plan.car], N_DRAWS + 1
    fixed = np.zeros((draws, model.race_laps + 2))
    green, slow = np.zeros_like(fixed), np.zeros_like(fixed)
    for lap in range(1, car.laps + 1):
        old, new = _stint_at(car.stints, lap), _stint_at(plan.stints, lap)
        # Tyre pace does not matter while the field drives to a delta time.
        if not model.neutral[plan.car, lap] and (old.compound, old.age(lap)) != (new.compound, new.age(lap)):
            fixed[:, lap] += _tyre(model.params, new.compound, new.age(lap)) - _tyre(model.params, old.compound, old.age(lap))
    new_laps = [s.lap_end for s in plan.stints[:-1]]
    owed: dict[int, float] = defaultdict(float)
    for k, stop in enumerate(car.stops):
        if stop.lap in new_laps:
            continue
        fixed[:, stop.lap] -= stop.loss_in
        fixed[:, stop.lap + 1] -= stop.loss_out
        if stop.penalty_s:
            later = [l for l in new_laps if l > stop.lap]
            if k in plan.matched:
                owed[new_laps[plan.matched.index(k)]] += stop.penalty_s
            elif later:
                owed[later[0]] += stop.penalty_s
            else:
                plan.owed += stop.penalty_s
    share = model.pit_loss["in_lap_share"]
    real_laps = [s.lap for s in car.stops]
    for k, (lap, m) in enumerate(zip(new_laps, plan.matched)):
        for target in (green, slow):  # a penalty is served standing still, before the out-lap
            target[:, lap + 1] += owed[lap]
        if lap in real_laps:
            continue
        rng = np.random.default_rng([STRATEGY_SEED, car.number, 1, 100 + k if m is None else m])
        for status, target in (("green", green), ("neutral", slow)):
            sample = model.pit_samples[status]
            loss = np.median(rng.choice(sample, (draws, len(sample))), axis=1)
            loss[0] = np.median(sample)
            other = rng.choice(sample, draws) - np.median(sample)
            other[0] = 0.0
            if m is not None and car.stops[m].status in model.pit_samples:
                stop = car.stops[m]
                loss += stop.loss_in + stop.loss_out - stop.penalty_s - np.median(model.pit_samples[stop.status])
            else:
                loss += other
            target[:, lap] += share * loss
            target[:, lap + 1] += (1 - share) * loss
    return fixed, green, slow


def _queue_laps(model: RaceModel, w: Window, pit: np.ndarray) -> np.ndarray:
    """Laps on which the real field had closed up behind the safety car."""
    formed = np.zeros(model.race_laps + 1, dtype=bool)
    end = w.end if np.isfinite(w.end) else np.inf
    for n in range(1, model.race_laps + 1):
        # The restart lap itself ends just after ``end``: look at its train too.
        with np.errstate(invalid="ignore"):
            ok = (model.crossing[:, n] > w.start) & (model.crossing[:, n - 1] < end) & ~pit[:, n]
        t = np.sort(model.crossing[ok, n])
        formed[n] = len(t) >= 5 and float(np.median(np.diff(t))) < QUEUE_FORMED_GAP_S
    return formed


def simulate_strategy(model: RaceModel, changes: list[dict[str, Any]]) -> dict[str, Any]:
    """Simulates new strategies for any number of drivers of one race.

    Args:
        model: Result of :func:`analyse_race`.
        changes: ``{driver_number, start_compound, stops: [{lap, compound}]}``
            per edited driver; ``lap`` is the in-lap, ``compound`` the new set.

    Returns:
        JSON-serialisable hypothetical result, see ``docs/strategy-model.md``.

    Raises:
        StrategyError: The race or a strategy cannot be simulated.
    """
    if not model.supported:
        raise StrategyError(f"This race cannot be simulated. {model.reason}")
    numbers = [c.get("driver_number") for c in changes]
    if len(set(numbers)) != len(numbers):
        raise StrategyError("Each driver can only be changed once per scenario.")
    warnings: list[dict[str, Any]] = []
    plans = [_plan(model, c, warnings) for c in changes]
    active = [p for p in plans if not p.noop]

    draws, n_cars, n_laps = N_DRAWS + 1, len(model.cars), model.race_laps
    real = model.crossing
    cross = np.broadcast_to(real, (draws, *real.shape)).copy()
    pit = model.pit.copy()  # in-laps and out-laps
    in_lap = np.zeros_like(pit)
    tyre_pace = np.full((draws, n_cars, n_laps + 1), np.nan)
    new_stints = {p.car: p.stints for p in active}
    for i, car in enumerate(model.cars):
        own = new_stints.get(i, car.stints)
        if i in new_stints:
            pit[i] = False
            for lap in [s.lap_end for s in own[:-1]] + car.pit_passages:
                pit[i, lap : lap + 2] = True
                in_lap[i, lap] = True
        if car.tyre_issue is None and np.isfinite(model.pace[0, i]):
            for s in own:
                if s.compound in model.params:
                    off, deg = model.params[s.compound]
                    n = np.arange(s.lap_start, s.lap_end + 1)
                    tyre_pace[:, i, n] = (model.pace[:, i] + off)[:, None] + deg[:, None] * (s.age_at_start + n - s.lap_start)

    if active:
        _run(model, active, cross, pit, in_lap, tyre_pace)

    # --- Chequered flag and ranking --------------------------------------
    lap_counts = np.array([c.laps for c in model.cars], dtype=int)
    running = np.array([c.running for c in model.cars], dtype=bool)
    ranked = np.array([c.position is not None for c in model.cars], dtype=bool)
    offsets = np.array([c.offset for c in model.cars])
    for p in active:
        offsets[p.car] += p.owed
    adjust = np.array([c.lap_adjust for c in model.cars], dtype=int)
    real_flag = float(np.nanmin(np.where(running & (lap_counts == n_laps), real[:, n_laps], np.nan)))
    finish_laps = np.broadcast_to(lap_counts, (draws, n_cars)).copy()
    finish_time = np.broadcast_to(real[np.arange(n_cars), lap_counts] + offsets, (draws, n_cars)).copy()
    estimated = np.zeros((draws, n_cars), dtype=bool)
    for k in range(draws if active else 0):
        with np.errstate(invalid="ignore"):
            moved = (np.abs(cross[k] - real) > 1e-9).any(axis=1)
        finish_laps[k], times, _, estimated[k] = _finish(cross[k], lap_counts, running, n_laps, moved, real_flag, adjust)
        finish_time[k] = times + offsets
    key = np.where(ranked, -finish_laps * 1e6 + finish_time, np.inf)
    positions = np.argsort(np.argsort(key, axis=1, kind="stable"), axis=1) + 1
    edited = {p.car for p in active}
    lost = finish_time - (real[np.arange(n_cars), lap_counts] + np.array([c.offset for c in model.cars]))
    chosen = _representative(positions, finish_laps, lost, sorted(edited), np.flatnonzero(ranked)) if active else 0
    for i in np.flatnonzero(estimated[chosen]):
        warnings.append(
            {"code": "estimated_lap", "driver_number": model.cars[i].number,
             "message": f"{model.cars[i].acronym or model.cars[i].number} completes a lap that was never driven. It repeats the driver's last real lap time."}
        )

    p10, p90 = np.percentile(positions[1:], [10, 90], axis=0, method="nearest")
    winner = int(np.argmin(key[chosen]))
    rows = []
    for i in np.argsort(key[chosen], kind="stable"):
        car = model.cars[i]
        new = int(positions[chosen, i]) if ranked[i] else None
        lap_down = int(finish_laps[chosen, winner] - finish_laps[chosen, i])
        # Same-lap finish times are comparable; otherwise report whole laps.
        comparable = bool(ranked[i]) and i in edited and finish_laps[chosen, i] == car.laps
        spread = _time_range(lost[1:, i], finish_laps[1:, i] == car.laps) if comparable else (np.nan, np.nan)
        rows.append(
            {
                "driver_number": car.number, "name_acronym": car.acronym, "status": car.status,
                "edited": int(i) in edited,
                "new_position": new, "real_position": car.position,
                "position_change": None if new is None else car.position - new,
                "position_p10": int(p10[i]) if ranked[i] else None,
                "position_p90": int(p90[i]) if ranked[i] else None,
                "within_uncertainty": bool(ranked[i] and new != car.position and p10[i] <= car.position <= p90[i]),
                "laps_completed": int(finish_laps[chosen, i]), "real_laps_completed": car.laps,
                "gap_to_winner_s": _r(finish_time[chosen, i] - finish_time[chosen, winner]) if ranked[i] and lap_down == 0 else None,
                "laps_down": lap_down if ranked[i] else None,
                "race_time_change_s": _r(lost[chosen, i]) if comparable else None,
                "race_time_change_p10": _r(spread[0]),
                "race_time_change_p90": _r(spread[1]),
            }
        )
    for row in rows:
        if row["edited"] and row["within_uncertainty"]:
            warnings.append(
                {"code": "within_uncertainty", "driver_number": row["driver_number"],
                 "message": f"{row['name_acronym'] or row['driver_number']}: the position change is within the model uncertainty."}
            )
    # A flagged-off car stops at its new last lap; estimated laps are not charted.
    shown = np.minimum(finish_laps[chosen], lap_counts)
    point = cross[chosen].copy()
    for i in range(n_cars):
        point[i, shown[i] + 1 :] = np.nan
    chart = _series(point, shown)
    return {
        "category": CATEGORY,
        "race_laps": n_laps,
        "changed": bool(active),
        "result": rows,
        "drivers": [
            {
                "driver_number": car.number, "name_acronym": car.acronym, "edited": i in edited,
                "stints": [_stint_dict(s) for s in new_stints.get(i, car.stints)] if car.tyre_issue is None else [],
                "laps": chart[i],
            }
            for i, car in enumerate(model.cars)
        ],
        "warnings": warnings,
        "simulations": N_DRAWS,
    }


def _time_range(lost: np.ndarray, same: np.ndarray) -> tuple[float, float]:
    """P10 and P90 of the race-time change over draws with the real lap count."""
    if not same.any():
        return np.nan, np.nan
    low, high = np.percentile(lost[same], [10, 90])
    return float(low), float(high)


def _representative(positions: np.ndarray, laps: np.ndarray, lost: np.ndarray, edited: list[int], ranked: np.ndarray) -> int:
    """The draw shown as the nominal run, one for the whole scenario.

    A run with median parameters is not the median outcome, because passes
    happen or do not. So the shown run is the draw with the fewest edited
    drivers outside their own P10-P90 range, then the one closest to the medians.
    """
    outside, distance = np.zeros(len(laps)), np.zeros(len(laps))
    for i in [i for i in edited if i in ranked]:
        usual = np.percentile(laps[1:, i], 50, method="nearest")
        same = laps[:, i] == usual
        p10, p50, p90 = np.percentile(positions[1:, i], [10, 50, 90], method="nearest")
        t10, t50, t90 = np.percentile(lost[1:, i][same[1:]], [10, 50, 90])
        outside += ~same | (positions[:, i] < p10) | (positions[:, i] > p90) | (lost[:, i] < t10) | (lost[:, i] > t90)
        distance += np.abs(positions[:, i] - p50) / max(1.0, p90 - p10) + np.abs(lost[:, i] - t50) / max(0.1, t90 - t10)
    typical = np.percentile(positions[1:, ranked], 50, axis=0, method="nearest")
    distance += 0.01 * np.abs(positions[:, ranked] - typical).sum(axis=1)
    return int(np.lexsort((distance, outside))[0])


def _run(
    model: RaceModel, plans: list[Plan], cross: np.ndarray, pit: np.ndarray, in_lap: np.ndarray,
    tyre_pace: np.ndarray,
) -> None:
    """Drives the shifted cars lap by lap, all draws at once (updates ``cross``).

    Edited cars always take part. Any other car takes part from the lap on which
    it meets a shifted car in at least one draw, and that lap is then repeated
    with it. Two cars without a shift never influence each other, so a car that
    meets no shifted car keeps its real crossing times bit by bit.
    """
    (draws, n_cars), n_laps = cross.shape[:2], model.race_laps
    real, row = model.crossing, np.arange(cross.shape[0])
    is_edited = np.zeros(n_cars, dtype=bool)
    fixed = np.zeros((draws, n_cars, n_laps + 2))
    green, slow = np.zeros_like(fixed), np.zeros_like(fixed)
    foreign = np.zeros((n_cars, n_laps + 1), dtype=bool)
    for p in plans:
        is_edited[p.car] = True
        fixed[:, p.car], green[:, p.car], slow[:, p.car] = _deltas(model, p)
        foreign[p.car] = _foreign_laps(model, p)
    lap_time = np.diff(real, axis=1, prepend=np.nan)
    queues = [(j, w, _queue_laps(model, w, model.pit)) for j, w in enumerate(model.windows) if w.kind == "SC"]
    leader = np.array([np.nanmin(col) if np.isfinite(col).any() else np.inf for col in real.T])
    sc_lap, sc_starts, sc_seconds = _sc_laps(model, lap_time)
    quickest = _catch_up_laps(model, lap_time)
    really_passed = _real_passes(real, model.pit, n_laps)

    shift = np.zeros((draws, n_cars))
    status = np.zeros((draws, n_cars), dtype=bool)  # stop happened under SC/VSC
    exposure = np.zeros((draws, n_cars))
    queued = np.zeros((draws, n_cars, len(model.windows)), dtype=bool)  # place in the SC queue is fixed
    # Per car and rival: chance of not having passed yet, and the level the
    # accumulated chance must reach. Uniform levels turn it into a random pass.
    unpassed = np.ones((draws, n_cars, n_cars))
    level = np.stack([np.random.default_rng([STRATEGY_SEED, c.number, 2]).uniform(size=(draws, n_cars)) for c in model.cars], axis=1)
    level[0] = PASS_LEVEL

    def drive(n: int, d: np.ndarray) -> None:
        """One lap of car ``d[draw]``. All cars ahead of it are done."""
        previous, now, own = cross[:, :, n - 1], cross[:, :, n], is_edited[d]
        own_prev, base = previous[row, d], real[d, n]
        tent = base + shift[row, d] + fixed[row, d, n]
        # Around an SC stop that is new or gone, the real laps show a car that was
        # somewhere else in the queue. Use what cars at this place really drove.
        lost = sc_lap[d, n] & foreign[d, n]
        if lost.any():
            seconds = _lap_at(own_prev, sc_starts, sc_seconds)
            lost &= np.isfinite(seconds)
            tent = np.where(lost, own_prev + seconds, tent)
            exposure[row, d] = np.where(lost, 0.0, exposure[row, d])
            for j, w in enumerate(model.windows):
                queued[row, d, j] |= lost & (w.kind == "SC")
        # A shifted car meets the SC/VSC at another point of its lap than it
        # really did. The difference cancels out once the period is over.
        if model.windows:
            raw_tent, change = tent, np.zeros(draws)
            clock = np.concatenate([base, raw_tent - exposure[row, d]])
            clock = clock[np.isfinite(clock)]
            near = [(j, w) for j, w in enumerate(model.windows) if len(clock) and clock.max() > w.start - 60 and clock.min() < w.end + 60]
            for _ in range(3 if near else 0):
                tent = raw_tent + change - exposure[row, d]
                change = sum((w.slowdown * (w.elapsed(tent) - w.elapsed(base)) * ~queued[row, d, j] for j, w in near), np.zeros(draws))
            tent = raw_tent + change - exposure[row, d]
            exposure[row, d] = np.where(np.isfinite(change), change, exposure[row, d])
        if own.any():
            under = np.zeros(draws, dtype=bool)
            for w in model.windows:
                under |= (tent >= w.start) & (tent <= w.end)
            status[row, d] = np.where(in_lap[d, n], under, status[row, d])
            tent = tent + np.where(status[row, d], slow[row, d, n], green[row, d, n])
        with np.errstate(invalid="ignore"):
            # Nobody gets past the safety car, also not on an in-lap or out-lap:
            # the real leader followed it, so his crossing is the earliest one.
            for j, w, formed in queues:
                early = formed[n] & (own_prev < w.end) & (tent < leader[n])
                if early.any():
                    tent = np.where(early, leader[n], tent)
                    queued[row, d, j] |= early
                    exposure[row, d] = np.where(early, 0.0, exposure[row, d])
            live = np.isfinite(tent) & (np.abs(tent - base) > 1e-9)
            moved = np.abs(now - real[:, n]) > 1e-9
            gap_real = base[:, None] - real[:, n][None, :]  # >0: that car was ahead
            # --- Traffic: cars ahead on the same lap ---------------------
            meets = (previous < own_prev[:, None]) & np.isfinite(now) & (live[:, None] | moved)
            faster = tyre_pace[:, :, n] - tyre_pace[row, d, n][:, None]
            raw = lap_time[:, n][None, :] - (tent - own_prev)[:, None]
            faster = np.where(np.isfinite(faster), faster, raw)
            other_pits = pit[:, n][None, :]
            racing = (~model.neutral[d, n] & ~pit[d, n])[:, None]
            in_range = meets & (own_prev[:, None] - previous < PASS_RANGE_S)
            left = np.ones(in_range.shape)
            if in_range.any():
                chance = np.where(in_range & racing & ~other_pits, pass_probability(faster), 0.0)
                left = np.where(in_range, unpassed[row, d] * (1 - np.nan_to_num(chance)), 1.0)
            unpassed[row, d] = left
            free = other_pits | model.trouble[:, n][None, :] | (really_passed[n][d] & ~sc_lap[d, n][:, None])
            free = free | ((1 - left >= level[row, d]) & in_range & racing)
            need = np.where(gap_real > 0, np.minimum(FOLLOWING_GAP_S, gap_real), FOLLOWING_GAP_S)
            wall = np.where(meets & ~free, now + need, -np.inf).max(axis=1)
            held = ~pit[d, n] & (wall > tent)
            tent = np.where(held, wall, tent)
            # --- Safety-car queue ----------------------------------------
            for j, w, formed in queues:
                use = (live | held) & ~pit[d, n] & (tent >= w.start) & (own_prev < w.end) & formed[n]
                if use.any():
                    joined = _join_queue(tent, d, n, previous, now, pit, gap_real, leader)
                    # Closing up has a limit, the pace of a catching car.
                    joined = np.maximum(joined, np.minimum(tent, own_prev + quickest[d]))
                    tent = np.where(use, joined, tent)
                    queued[row, d, j] |= use
                    exposure[row, d] = np.where(use, 0.0, exposure[row, d])
            # A car nobody edited has no reason to beat its real race.
            tent = np.where(own, tent, np.maximum(tent, base))
        shift[row, d] = np.where(np.isfinite(tent), tent - base, shift[row, d])
        now[row, d] = np.where(np.abs(shift[row, d]) > 1e-9, tent, base)

    changed = np.abs(fixed) + np.abs(green) + np.abs(slow)
    first = int(np.flatnonzero(changed.any(axis=(0, 1)))[0])
    taking_part = is_edited.copy()
    for n in range(first, n_laps + 1):
        state = (shift, status, exposure, queued, unpassed)
        before = [a.copy() for a in state]
        while True:
            cars = np.flatnonzero(taking_part & np.isfinite(real[:, n]))
            order = cars[np.argsort(cross[:, cars, n - 1], axis=1, kind="stable")]
            for r in range(len(cars)):
                drive(n, order[:, r])
            rest = np.flatnonzero(~taking_part & np.isfinite(real[:, n]))
            if not len(rest) or not len(cars):
                break
            with np.errstate(invalid="ignore"):
                then, now = cross[:, cars, n - 1][:, :, None], cross[:, cars, n][:, :, None]
                meets = (np.abs(now[:, :, 0] - real[cars, n]) > 1e-9)[:, :, None] & (then < real[rest, n - 1])
                meets &= (real[rest, n] < now + FOLLOWING_GAP_S) | (real[rest, n - 1] - then < PASS_RANGE_S)
            joining = meets.any(axis=(0, 1))
            if not joining.any():
                break
            # Take the train behind it along, it would only join a moment later.
            for k in np.argsort(real[rest, n]):
                gap = real[rest[k], n] - real[rest[joining], n]
                joining[k] |= bool(((gap > 0) & (gap < 2 * PASS_RANGE_S)).any())
            taking_part[rest[joining]] = True
            for a, old in zip(state, before):
                a[...] = old
            cross[:, cars, n] = real[cars, n]
        unpassed[:, ~taking_part] = 1.0  # out of range of every shifted car
        taking_part = is_edited | (np.abs(shift) > 1e-9).any(axis=0)


def _sc_laps(model: RaceModel, lap_time: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """What cars drove behind the safety car, by the moment they started the lap.

    Returns:
        Mask ``[car, lap]`` of laps touching a full SC, then the start times (in
        ascending order) and lap times of those driven without a pit stop.
    """
    real = model.crossing
    touched = np.zeros(real.shape, dtype=bool)
    for w in model.windows:
        if w.kind == "SC":
            with np.errstate(invalid="ignore"):
                touched[:, 1:] |= (real[:, 1:] > w.start) & (real[:, :-1] < w.end)
    use = touched & ~model.pit[:, : real.shape[1]] & np.isfinite(lap_time)
    use[:, :2] = False  # the standing start
    car, lap = np.nonzero(use)
    starts, seconds = real[car, lap - 1], lap_time[car, lap]
    order = np.argsort(starts, kind="stable")
    return touched, starts[order], seconds[order]


def _lap_at(moment: np.ndarray, starts: np.ndarray, seconds: np.ndarray) -> np.ndarray:
    """Lap time a car crossing the line at ``moment`` would drive under the SC.

    Interpolated between the cars that really crossed just before and after it,
    on whatever lap they were. nan when nobody was near.
    """
    if not len(starts):
        return np.full(moment.shape, np.nan)
    after = np.clip(np.searchsorted(starts, moment), 0, len(starts) - 1)
    before = np.maximum(after - 1, 0)
    near = np.minimum(np.abs(starts[after] - moment), np.abs(starts[before] - moment)) <= SC_REFERENCE_RANGE_S
    return np.where(near, np.interp(moment, starts, seconds), np.nan)


def _catch_up_laps(model: RaceModel, lap_time: np.ndarray) -> np.ndarray:
    """Quickest lap per car while closing up to the safety-car queue."""
    green = np.where(model.neutral | model.pit[:, : lap_time.shape[1]], np.nan, lap_time)
    green[:, :2] = np.nan
    typical = float(np.nanmedian(green))
    own = np.array([np.nanmedian(v) if np.isfinite(v).any() else typical for v in green])
    return SC_CATCH_UP * own


def _foreign_laps(model: RaceModel, plan: Plan) -> np.ndarray:
    """In-lap, out-lap and catch-up lap of every added or removed stop."""
    old, new = {s.lap for s in model.cars[plan.car].stops}, {s.lap_end for s in plan.stints[:-1]}
    out = np.zeros(model.race_laps + 4, dtype=bool)
    for lap in old ^ new:
        out[lap : lap + 3] = True
    for lap in old & new:
        out[lap : lap + 2] = False  # this stop is still in the real laps
    return out[: model.race_laps + 1]


def _real_passes(real: np.ndarray, pit: np.ndarray, n_laps: int) -> np.ndarray:
    """``[lap, car, rival]``: the car passed this rival on track around that lap."""
    n_cars = len(real)
    flips = np.zeros((n_laps + 1, n_cars, n_cars), dtype=bool)
    for n in range(2, n_laps + 1):
        with np.errstate(invalid="ignore"):
            behind = real[:, None, n - 1] > real[None, :, n - 1]
            ahead = real[:, None, n] < real[None, :, n]
        flips[n] = behind & ahead & ~pit[:, None, n] & ~pit[None, :, n]
    near = np.zeros_like(flips)
    for n in range(2, n_laps + 1):
        near[n] = flips[max(2, n - REAL_PASS_WINDOW) : n + REAL_PASS_WINDOW + 1].any(axis=0)
    return near


def _join_queue(
    tent: np.ndarray, d: np.ndarray, n: int, previous: np.ndarray, now: np.ndarray, pit: np.ndarray, gap_real: np.ndarray,
    leader: np.ndarray,
) -> np.ndarray:
    """New crossing time of a car that has closed up in the safety-car queue.

    Its place in the order is the one it had a lap earlier, because nobody
    overtakes under the safety car. Cars in the pits are left out. Only cars that
    cross the line in the same pass of the field count, so a lapped car is not
    pulled forward by a lap. The first car drives where the real leader drove,
    because the safety car sets the pace.
    """
    row = np.arange(len(tent))
    passes = np.searchsorted(leader, tent, side="right") - 1
    pass_start = leader[np.clip(passes, 0, len(leader) - 1)]
    with np.errstate(invalid="ignore"):
        ahead = np.isfinite(now) & ~pit[:, n][None, :] & (previous < previous[row, d][:, None])
        before = np.where(ahead, now, -np.inf)
    car, front = before.argmax(axis=1), before.max(axis=1)
    # Still behind the car it really followed: keep the real gap, unless this car
    # is closer already. Closing up never means dropping back to an old gap.
    behind = np.where(gap_real > 0, gap_real, np.inf)
    kept = np.isfinite(behind[row, car]) & (behind[row, car] <= behind.min(axis=1) + 1e-9)
    leads = ~np.isfinite(front)
    front = np.where(leads, -1e12, front)
    wanted = np.where(kept, np.minimum(behind[row, car], np.maximum(tent - front, SC_QUEUE_GAP_S)), SC_QUEUE_GAP_S)
    joined = np.where(front >= pass_start - 1e-9, front + wanted, tent)
    return np.where(leads, leader[n], joined)
