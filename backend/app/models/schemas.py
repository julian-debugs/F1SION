"""Data models and Pydantic schemas for the F1SION API.

Defines request/response contracts for F1 sessions, track layouts,
drivers, lap telemetry, and machine learning predictions.
"""

from typing import Literal, Optional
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
