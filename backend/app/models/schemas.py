"""Data models and Pydantic schemas for the F1SION API.

Defines request/response contracts for F1 sessions, track layouts,
drivers, lap telemetry, and machine learning predictions.
"""

from typing import Literal, Optional, Union
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """Health check response payload."""
    status: str = Field(..., description="Service status indicator")
    service: str = Field(..., description="Service name")
    shutdown_enabled: Optional[bool] = Field(
        None,
        description="True when POST /api/shutdown is active (dev session started via run_dev.sh)",
    )


class SessionResponse(BaseModel):
    """F1 championship session metadata."""
    session_key: int = Field(..., description="Unique session identifier in OpenF1")
    meeting_key: int = Field(..., description="Grand Prix weekend meeting identifier")
    year: int = Field(..., description="Championship year")
    country_name: str = Field(..., description="Host country name")
    location: str = Field(..., description="Circuit geographical location or city")
    circuit_short_name: str = Field(..., description="Circuit short name (e.g. Monza, Spa)")
    session_name: str = Field(..., description="Session title (e.g. Practice 1, Qualifying, Race)")
    session_type: str = Field(..., description="Session type category")
    date_start: str = Field(..., description="ISO 8601 start timestamp")
    date_end: str = Field(..., description="ISO 8601 end timestamp")
    gmt_offset: Optional[str] = Field(None, description="Local GMT offset")
    is_cancelled: Optional[bool] = Field(
        None, description="True when OpenF1 marks the session as cancelled (no data exists)"
    )


class DriverResponse(BaseModel):
    """Driver profile and team branding."""
    driver_number: int = Field(..., description="Permanent racing car number")
    broadcast_name: str = Field(..., description="Broadcast overlay name (e.g. M VERSTAPPEN)")
    full_name: Optional[str] = Field(None, description="Driver full name")
    name_acronym: str = Field(..., description="Three-letter FIA acronym (e.g. VER)")
    team_name: str = Field(..., description="Constructor or team name")
    team_colour: str = Field(..., description="Team livery color in HEX format (#RRGGBB)")
    headshot_url: Optional[str] = Field(None, description="Official driver portrait URL")
    country_code: Optional[str] = Field(None, description="Country code (e.g. NLD, GBR)")
    position: Optional[int] = Field(None, description="Qualifying or race position")
    no_classification: Optional[bool] = Field(
        None,
        description=(
            "True when the driver has no classified result or no timed lap "
            "(no result row, null position, DNS, or no qualifying time); never a fake position"
        ),
    )


class TrackPoint(BaseModel):
    """Spatial coordinate point along the circuit geometry."""
    raw_x: float = Field(..., description="Raw coordinate X from telemetry")
    raw_y: float = Field(..., description="Raw coordinate Y from telemetry")
    norm_x: float = Field(..., description="Normalized X coordinate in [0.0, 1.0]")
    norm_y: float = Field(..., description="Normalized Y coordinate in [0.0, 1.0]")
    sector: int = Field(1, description="Circuit sector identifier (1, 2, or 3)")


class CircuitBounds(BaseModel):
    """Bounding box boundaries for canvas scaling."""
    min_x: float
    max_x: float
    min_y: float
    max_y: float
    width: float
    height: float


class SectorSplits(BaseModel):
    """Sector timing split benchmarks in seconds."""
    sector_1: float
    sector_2: float
    sector_3: float


class TrackLayoutResponse(BaseModel):
    """Track layout geometry ready for SVG/Canvas rendering."""
    points: list[TrackPoint] = Field(..., description="Ordered coordinate sequence of the track")
    driver_number: int = Field(..., description="Driver number used for reference lap")
    lap_duration: float = Field(..., description="Lap duration in seconds")
    bounds: CircuitBounds = Field(..., description="Spatial bounding dimensions")
    sectors: Optional[SectorSplits] = Field(None, description="Sector durations")


class TrajectoryPoint(BaseModel):
    """Timestamped telemetry sample along the driver's fastest lap."""
    x: float = Field(..., description="Raw telemetry X coordinate")
    y: float = Field(..., description="Raw telemetry Y coordinate")
    t: float = Field(..., description="Elapsed seconds since lap start")
    sector: int = Field(1, description="Circuit sector at this timestamp (1, 2, or 3)")
    speed: Optional[int] = Field(
        None, description="Recorded car speed in km/h at this timestamp (FIA car_data)"
    )
    throttle: Optional[int] = Field(
        None, description="Throttle application in percent (0-100) at this timestamp"
    )
    brake: Optional[int] = Field(
        None, description="Brake application in percent (0 or 100) at this timestamp"
    )


class TrajectoryResponse(BaseModel):
    """Real-time trajectory of a driver's fastest lap for playback simulation."""
    driver_number: int = Field(..., description="Driver the trajectory belongs to")
    lap_duration: float = Field(..., description="Lap duration in seconds")
    points: list[TrajectoryPoint] = Field(
        ..., description="Chronological samples ordered by elapsed lap time"
    )


class TelemetrySample(BaseModel):
    """One raw car_data sample; missing channels stay null."""
    t: float = Field(..., description="Seconds since lap start")
    speed: float = Field(..., description="Speed in km/h")
    throttle: Optional[float] = Field(None, description="Throttle in percent")
    brake: Optional[bool] = Field(None, description="Brake applied (on/off in the source)")
    gear: Optional[int] = Field(None, description="Engaged gear")


class LapTelemetryResponse(BaseModel):
    """Raw telemetry of a driver's fastest lap (actual data)."""
    driver_number: int
    lap_number: Optional[int] = None
    lap_duration: float = Field(..., description="Lap duration in seconds")
    classified_best: Optional[float] = Field(
        None,
        description=(
            "Best time in the official session classification; differs from "
            "lap_duration e.g. when the fastest lap was deleted. Null if unknown."
        ),
    )
    samples: list[TelemetrySample]


class DriverLapResponse(BaseModel):
    """Fastest lap and sector split times for an individual driver."""
    driver_number: int
    lap_duration: Optional[float] = None
    duration_sector_1: Optional[float] = None
    duration_sector_2: Optional[float] = None
    duration_sector_3: Optional[float] = None
    compound: Optional[str] = None
    date_start: Optional[str] = None


class PredictionContext(BaseModel):
    """Weekend context attached to a race prediction."""
    circuit: Optional[str] = Field(None, description="Circuit short name")
    country: Optional[str] = Field(None, description="Host country")
    location: Optional[str] = Field(None, description="Circuit location / city")
    date: Optional[str] = Field(None, description="Race start timestamp")
    rain: bool = Field(
        False,
        description=(
            "True when conditions were majority-wet in practice or qualifying "
            "(pre-race sessions only; race-session weather is never used)"
        ),
    )
    air_temp: Optional[float] = Field(None, description="Mean air temperature (°C)")
    track_temp: Optional[float] = Field(None, description="Mean track temperature (°C)")
    model_source: str = Field(..., description="Prediction engine used (ML blend or baseline)")
    weather_samples: Optional[int] = Field(
        None,
        description=(
            "Total OpenF1 weather samples aggregated from the pre-race "
            "sessions only (race-session weather is never used)"
        ),
    )
    weather_sessions: Optional[list[str]] = Field(
        None,
        description=(
            "Names of the pre-race sessions that supplied the weather summary"
        ),
    )
    sprint_weekend: Optional[bool] = Field(
        None, description="True if the weekend included a sprint format"
    )
    practice_sessions: Optional[list[str]] = Field(
        None, description="Names of the practice sessions that contributed data"
    )
    practice_note: Optional[str] = Field(
        None, description="Human-readable note on practice data availability"
    )
    grid_source: Optional[str] = Field(
        None,
        description=(
            "Origin of the race-wide grid used for grid_position: "
            "'starting_grid' (official), 'qualifying_result' or "
            "'qualifying_lap_order' (fallbacks); null when no grid is known"
        ),
    )
    grid_provisional: Optional[bool] = Field(
        None,
        description=(
            "True when the grid is not the official starting_grid, so "
            "grid penalties and pit-lane starts may be missing"
        ),
    )
    engine: Optional[dict] = Field(
        None,
        description=(
            "Transparency trace of the prediction engine: model source, "
            "blend weights, active feature weights (dry/rain), noise sigma, "
            "chaos range, Monte-Carlo run count and seed."
        ),
    )


class MlInput(BaseModel):
    """One learned-model input for a driver (lineage of the ML feature vector).

    Carried in ``predictions[i].explanation.ml_inputs`` (a list of these, or
    ``None`` when the learned model was not used). ``predictions`` stays an
    untyped ``list[dict]`` so the block is passed through unchanged.
    """
    feature: str
    label: str
    source: str
    value: Optional[float] = Field(None, description="Raw value; None when missing")
    model_input: float = Field(..., description="Value actually fed to the model")
    imputed: bool
    fill: Optional[Literal["training_median", "fallback_constant"]] = None
    used_by_model: bool


class RacePredictionResponse(BaseModel):
    """Full predicted race outcome: one entry per driver."""
    context: PredictionContext
    predictions: list[dict] = Field(
        ...,
        description=(
            "Drivers ordered by expected finish. Each entry carries the "
            "identity fields of DriverResponse plus predicted_position, "
            "p_win, p_podium, p_points, expected_points, top_factors and "
            "an explanation block (structured feature contributions, DNF "
            "shrinkage detail and the simulated finish-position distribution)."
        ),
    )


class ReviewMetrics(BaseModel):
    """Per-race ordering metrics of one method (None when too few drivers)."""
    spearman: Optional[float] = Field(
        None, description="Rank correlation with the official finishing order of the classified drivers"
    )
    mae_rank: Optional[float] = Field(None, description="Mean absolute rank error")
    top3: Optional[float] = Field(None, description="Share of the true top three found")


class ReviewResult(BaseModel):
    """Official result of one driver (an actual result, not a label)."""
    position: Optional[int] = Field(None, description="Official classified position; null if not classified")
    status: Literal["classified", "not_classified", "dns", "dsq", "no_result"]
    laps: Optional[int] = None


class ReviewDriver(BaseModel):
    """One driver in one backtested race: prediction next to the result."""
    driver_number: int
    name_acronym: str
    full_name: Optional[str] = None
    team_name: Optional[str] = None
    team_colour: Optional[str] = None
    grid_position: Optional[int] = None
    predicted_rank: int = Field(..., description="Served blend: rank among all starters")
    baseline_rank: int = Field(..., description="Deterministic baseline alone")
    p_win: float = Field(..., description="Simulated win probability (not an observed frequency)")
    p_podium: float
    p_points: float
    actual: ReviewResult


class ReviewRace(BaseModel):
    """One backtested Grand Prix."""
    round: int
    circuit: str
    country: Optional[str] = None
    date: str
    rain: bool
    grid_source: Optional[str] = None
    grid_provisional: bool
    metrics: dict[str, ReviewMetrics] = Field(..., description="Keys: blend, baseline, naive (finish = grid)")
    drivers: list[ReviewDriver]


class ReviewMiss(BaseModel):
    """A large gap between predicted order and result."""
    round: int
    circuit: str
    name_acronym: str
    team_colour: Optional[str] = None
    predicted_rank: int = Field(..., description="Rank among all starters")
    expected_rank: int = Field(..., description="Predicted order among the classified drivers only")
    actual_position: int
    error: int = Field(..., description="Result minus predicted order among classified drivers")


class ReviewDriverSummary(BaseModel):
    """Season error of one driver (joined on name_acronym)."""
    name_acronym: str
    races: int
    mean_abs_error: float
    mean_error: float = Field(..., description="Negative: finished better than predicted")


class ReviewSummary(BaseModel):
    """Season aggregates over all backtested races."""
    races: int
    winner_races: int = Field(..., description="Races with a classified winner (denominator of winner_hits)")
    metrics: dict[str, ReviewMetrics]
    winner_hits: dict[str, int] = Field(..., description="Races whose winner was ranked first: blend, baseline, grid_p1")
    biggest_misses: list[ReviewMiss]
    drivers: list[ReviewDriverSummary]


class ReviewProtocol(BaseModel):
    """How the backtest was produced."""
    trained_on: list[int]
    feature_set: str
    blend: dict[str, float]
    simulations: int
    grid: str
    reproduces_eval_report: bool


class ReviewSkipped(BaseModel):
    """A scheduled race that is not in the review."""
    circuit: str
    date: str
    reason: str


class SeasonReviewResponse(BaseModel):
    """Backtest of a finished season: model predictions against actual results.

    A backtest by a model trained on earlier seasons only. It is not what
    F1SION showed before each race.
    """
    year: int
    generated_at: str
    data_fetched_at: str
    protocol: ReviewProtocol
    skipped: list[ReviewSkipped]
    summary: ReviewSummary
    races: list[ReviewRace]


# ---------------------------------------------------------------------------
# Race-strategy simulator (app.ml.strategy)
#
# Three kinds of values are served and must stay distinguishable:
#   actual results  - what happened in the race (OpenF1 / official classification)
#   fitted model    - estimates from that race's laps, with uncertainty
#   hypothetical    - outcome of a strategy nobody drove; never a result or forecast
# ---------------------------------------------------------------------------

DryCompound = Literal["SOFT", "MEDIUM", "HARD"]
TyreCompound = Literal["SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"]
DriverRaceStatus = Literal["classified", "classified_retired", "retired", "dns", "dsq", "not_classified"]


class StrategyCurvePoint(BaseModel):
    """Fitted tyre model at one tyre age."""
    age: int = Field(..., description="Laps the set has completed before the lap")
    delta_s: Optional[float] = Field(
        ..., description="Fitted model: lap time relative to a new reference-compound tyre, in seconds"
    )
    p10: Optional[float] = Field(..., description="Fitted model: 10th percentile of delta_s")
    p90: Optional[float] = Field(..., description="Fitted model: 90th percentile of delta_s")
    extrapolated: bool = Field(..., description="True beyond the oldest set observed in this race")


class StrategyCompound(BaseModel):
    """Fitted tyre behaviour of one dry compound in this race."""
    compound: DryCompound
    usable: bool = Field(..., description="False when the fit is too weak to simulate this compound")
    reason: Optional[str] = Field(..., description="Why the compound is not usable; null when usable")
    is_reference: bool = Field(..., description="The compound whose offset is defined as 0")
    offset_s: Optional[float] = Field(..., description="Fitted model: pace offset of a new set to the reference (s)")
    offset_low: Optional[float] = Field(..., description="Fitted model: 5th percentile of offset_s")
    offset_high: Optional[float] = Field(..., description="Fitted model: 95th percentile of offset_s")
    degradation_s_per_lap: Optional[float] = Field(..., description="Fitted model: time lost per lap of tyre age (s)")
    degradation_low: Optional[float] = Field(..., description="Fitted model: 5th percentile of degradation")
    degradation_high: Optional[float] = Field(..., description="Fitted model: 95th percentile of degradation")
    clean_laps: int = Field(..., description="Actual: green-flag laps used for the fit")
    stints: int = Field(..., description="Actual: stints contributing clean laps")
    drivers: int = Field(..., description="Actual: drivers contributing clean laps")
    max_observed_age: int = Field(..., description="Actual: oldest tyre age seen in this race (laps)")
    max_allowed_age: int = Field(..., description="Oldest tyre age the simulator accepts (laps)")
    curve: list[StrategyCurvePoint] = Field(..., description="Fitted model: lap-time delta by tyre age")


class StrategyFit(BaseModel):
    """Quality figures of the fitted race model."""
    laps_used: int = Field(..., description="Clean laps used for the fit")
    lap_trend_s: Optional[float] = Field(..., description="Fitted model: lap-time change per race lap (fuel, track)")
    identifying_spread_laps: Optional[float] = Field(
        ..., description="How well tyre age can be told apart from the lap trend (laps; higher is better)"
    )
    residual_s: Optional[float] = Field(..., description="Typical error of the fitted lap times (s)")


class StrategyPitLoss(BaseModel):
    """Estimated race time lost by a normal pit stop: actual laps against fitted or reference laps."""
    green_s: Optional[float] = Field(None, description="Estimate: median green-flag loss, actual laps minus fitted clean laps (s)")
    green_p10: Optional[float] = Field(None, description="10th percentile of estimated green-flag losses (s)")
    green_p90: Optional[float] = Field(None, description="90th percentile of estimated green-flag losses (s)")
    in_lap_share: Optional[float] = Field(None, description="Share of the loss that falls on the in-lap")
    green_stops: int = Field(..., description="Normal green-flag stops measured")
    neutral_s: Optional[float] = Field(None, description="Loss under SC/VSC (s); see neutral_source")
    neutral_stops: int = Field(..., description="Normal SC/VSC stops measured")
    neutral_source: Optional[Literal["measured", "assumed_share_of_green"]] = Field(
        None, description="Whether neutral_s was measured or is an assumption; null when unknown"
    )


class StrategyNeutralisation(BaseModel):
    """Actual safety-car or virtual-safety-car period."""
    type: Literal["SC", "VSC"] = Field(..., description="Actual: safety car or virtual safety car")
    lap_start: Optional[int] = Field(..., description="Actual: first affected lap of the leader")
    lap_end: Optional[int] = Field(..., description="Actual: last affected lap of the leader")
    until_finish: bool = Field(..., description="True when the race ended neutralised")


class StrategyAssumption(BaseModel):
    """A constant or simplification behind the simulation."""
    key: str
    text: str
    value: Optional[Union[int, float, str]] = Field(None, description="The assumed constant; null for a plain simplification")
    evidence: str = Field(..., description="What the assumption rests on (rule, measurement, simplification, none)")


class StrategyStintInfo(BaseModel):
    """One set of tyres, laps inclusive. The parent field says whether it is actual or hypothetical."""
    compound: TyreCompound = Field(..., description="Compound of the set")
    lap_start: int = Field(..., description="First lap on the set")
    lap_end: int = Field(..., description="Last lap on the set")
    tyre_age_at_start: int = Field(..., description="Laps the set had completed before lap_start")


class StrategyRealStop(BaseModel):
    """Actual tyre change."""
    lap: int = Field(..., description="In-lap; the new set is used from the next lap")
    status: Literal["green", "neutral", "mixed"] = Field(..., description="Flag state (neutral = SC/VSC)")
    compound: TyreCompound = Field(..., description="Compound fitted at this stop")
    time_lost_s: Optional[float] = Field(..., description="Estimate of race time lost at this actual stop (near a safety car: race median adjusted by pit-lane time); null if unmeasurable")


class StrategyLap(BaseModel):
    """Order after one lap. The parent field says whether it is actual or hypothetical."""
    lap: int = Field(..., description="Completed lap")
    position: Optional[int] = Field(..., description="Position at the line; null if unknown")
    gap_to_leader_s: Optional[float] = Field(..., description="Time behind the first car on the same lap number (s)")


class StrategyRaceDriver(BaseModel):
    """What one driver actually did, and whether it can be edited."""
    driver_number: int
    name_acronym: Optional[str]
    full_name: Optional[str]
    team_name: Optional[str]
    team_colour: Optional[str] = Field(..., description="HEX colour (#RRGGBB)")
    real_position: Optional[int] = Field(..., description="Actual result: official finishing position")
    status: DriverRaceStatus = Field(..., description="Actual result: how the race ended for this driver")
    laps_completed: int = Field(..., description="Actual result: official completed laps")
    editable: bool
    editable_reason: Optional[str] = Field(..., description="Why the driver cannot be edited; null when editable")
    note: Optional[str] = Field(..., description="Restriction on an editable driver, if any")
    stints: list[StrategyStintInfo] = Field(..., description="Actual stints; empty when tyre data is unreliable")
    stops: list[StrategyRealStop] = Field(..., description="Actual stops; empty when tyre data is unreliable")
    pit_lane_passages: list[int] = Field(..., description="In-laps of pit-lane visits without a tyre change")
    time_correction_s: Optional[float] = Field(..., description="Official result minus timing-data clock (s), e.g. a penalty; inferred, not official, when the source is inferred_post_race_penalty")
    time_correction_source: Optional[
        Literal["official_gap", "race_control", "inferred_post_race_penalty"]
    ] = Field(..., description="Origin of the correction; inferred_post_race_penalty is a guess; null without a correction")
    laps: list[StrategyLap] = Field(..., description="Actual lap chart")


class StrategyAnalysisResponse(BaseModel):
    """Analysis of a finished race: actual data plus the tyre model fitted to it."""
    session_key: int
    category: Literal["actual_result_with_fitted_model"]
    supported: bool = Field(..., description="False when this race cannot be simulated")
    reason: Optional[str] = Field(..., description="Why the race is unsupported; null when supported")
    race_laps: int = Field(..., description="Actual result: laps completed by the winner")
    is_sprint_weekend: bool
    neutralisations: list[StrategyNeutralisation]
    compounds: list[StrategyCompound] = Field(..., description="Fitted model per dry compound")
    fit: StrategyFit
    pit_loss: StrategyPitLoss
    assumptions: list[StrategyAssumption]
    drivers: list[StrategyRaceDriver]


class StrategyStopInput(BaseModel):
    """One planned stop of a hypothetical strategy."""
    lap: int = Field(..., ge=1, le=200, description="In-lap; the new set is used from the next lap")
    compound: DryCompound


class StrategyChange(BaseModel):
    """Hypothetical strategy for one driver."""
    driver_number: int = Field(..., ge=1, le=999)
    start_compound: DryCompound
    stops: list[StrategyStopInput] = Field(default_factory=list, max_length=10)


class StrategySimulateRequest(BaseModel):
    """Body of POST /api/strategy/simulate."""
    session_key: int = Field(..., ge=1)
    changes: list[StrategyChange] = Field(
        ..., max_length=30, description="One entry per edited driver; unlisted drivers keep their real race"
    )


class StrategyResultRow(BaseModel):
    """One driver's outcome in the hypothetical scenario, next to the actual one."""
    driver_number: int
    name_acronym: Optional[str]
    status: DriverRaceStatus = Field(..., description="Actual result; retirements stay as they happened")
    edited: bool = Field(..., description="True when this driver's strategy differs from the real one")
    new_position: Optional[int] = Field(..., description="Hypothetical finishing position")
    real_position: Optional[int] = Field(..., description="Actual result: official finishing position")
    position_change: Optional[int] = Field(..., description="real_position - new_position; positive = gained")
    position_p10: Optional[int] = Field(..., description="Hypothetical: 10th percentile position (model uncertainty)")
    position_p90: Optional[int] = Field(..., description="Hypothetical: 90th percentile position (model uncertainty)")
    within_uncertainty: bool = Field(..., description="True when the position changed but the real position is inside p10-p90; false also when the position did not change")
    laps_completed: int = Field(..., description="Hypothetical completed laps")
    real_laps_completed: int = Field(..., description="Actual result: completed laps")
    gap_to_winner_s: Optional[float] = Field(..., description="Hypothetical gap; null when lapped or unclassified")
    laps_down: Optional[int] = Field(..., description="Hypothetical laps behind the winner")
    race_time_change_s: Optional[float] = Field(
        ..., description="Hypothetical race time minus actual (negative = faster); edited drivers only"
    )
    race_time_change_p10: Optional[float] = Field(..., description="Hypothetical: 10th percentile of race_time_change_s")
    race_time_change_p90: Optional[float] = Field(..., description="Hypothetical: 90th percentile of race_time_change_s")


class StrategyScenarioDriver(BaseModel):
    """Stints and lap chart of one driver in the scenario."""
    driver_number: int
    name_acronym: Optional[str]
    edited: bool
    stints: list[StrategyStintInfo] = Field(..., description="Hypothetical if edited, otherwise actual")
    laps: list[StrategyLap] = Field(..., description="Hypothetical lap chart")


class StrategyWarning(BaseModel):
    """Caveat of a scenario."""
    code: str = Field(..., description="tyre_age_extrapolated, estimated_lap or within_uncertainty")
    driver_number: int
    message: str


class StrategySimulationResponse(BaseModel):
    """A hypothetical scenario. Never an actual result and not a forecast."""
    session_key: int
    category: Literal["hypothetical_scenario"]
    race_laps: int = Field(..., description="Actual race distance used by the scenario")
    changed: bool = Field(..., description="False when the request equals the real race")
    result: list[StrategyResultRow] = Field(..., description="Hypothetical classification, best first")
    drivers: list[StrategyScenarioDriver]
    warnings: list[StrategyWarning]
    simulations: int = Field(..., description="Number of model draws behind the ranges")
