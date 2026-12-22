/**
 * TypeScript type definitions for F1SION.
 * Mirrors the backend Pydantic schemas in app.models.schemas.
 */

export interface Health {
  status: string;
  service: string;
  /** True when POST /api/shutdown is active (dev session started via run_dev.sh). */
  shutdown_enabled?: boolean;
}

export interface Session {
  session_key: number;
  meeting_key: number;
  year: number;
  country_name: string;
  location: string;
  circuit_short_name: string;
  session_name: string;
  session_type: string;
  date_start: string;
  date_end: string;
  gmt_offset?: string;
  /** True when the session was cancelled (no data, no prediction possible) */
  is_cancelled?: boolean;
}

export interface Driver {
  driver_number: number;
  broadcast_name: string;
  full_name?: string;
  name_acronym: string;
  team_name: string;
  team_colour: string;
  headshot_url?: string;
  country_code?: string;
  position?: number;
  /** True when the driver has no classified result/time (position is then absent) */
  no_classification?: boolean;
}

export interface TrackPoint {
  raw_x: number;
  raw_y: number;
  norm_x: number;
  norm_y: number;
  sector: number; // 1, 2, or 3
}

export interface CircuitBounds {
  min_x: number;
  max_x: number;
  min_y: number;
  max_y: number;
  width: number;
  height: number;
}

export interface SectorSplits {
  sector_1: number;
  sector_2: number;
  sector_3: number;
}

export interface TrackLayout {
  points: TrackPoint[];
  driver_number: number;
  lap_duration: number;
  bounds: CircuitBounds;
  sectors?: SectorSplits;
}

export interface DriverLap {
  driver_number: number;
  lap_duration?: number;
  duration_sector_1?: number;
  duration_sector_2?: number;
  duration_sector_3?: number;
  compound?: string;
  date_start?: string;
}

export interface TrajectoryPoint {
  x: number; // Raw telemetry X coordinate
  y: number; // Raw telemetry Y coordinate
  t: number; // Elapsed seconds since lap start
  sector: number; // 1, 2, or 3
  speed?: number | null; // Recorded car speed in km/h (FIA car_data telemetry)
  throttle?: number | null; // Throttle application in percent (0-100)
  brake?: number | null; // Brake application in percent (0 or 100)
}

export interface DriverTrajectory {
  driver_number: number;
  lap_duration: number;
  points: TrajectoryPoint[];
}

/** One raw car_data sample; missing channels stay null. */
export interface TelemetrySample {
  t: number; // Seconds since lap start
  speed: number; // km/h
  throttle?: number | null; // Percent
  brake?: boolean | null; // On/off in the source data
  gear?: number | null;
}

export interface LapTelemetry {
  driver_number: number;
  lap_number?: number | null;
  lap_duration: number;
  /** Best officially classified time; null if unknown */
  classified_best?: number | null;
  samples: TelemetrySample[];
}

/* ---------------------- Race Predictor (app.ml) ---------------------- */

/** One feature's contribution to the baseline pace-index (Engine Room). */
export interface ScoreComponent {
  feature: string;
  label: string;
  /** Weight used for this feature (dry/rain dependent) */
  weight: number;
  /** Normalised rank in [0, 1] among drivers with data (null when missing) */
  rank: number | null;
  /** Signed contribution relative to the midfield baseline of 0.5 */
  contribution: number | null;
  /** False when the feature had no data — its weight was redistributed */
  available: boolean;
}

/** DNF risk as fed into the simulation: raw season rate -> shrunk/clamped. */
export interface DnfDetail {
  raw_rate?: number | null;
  races?: number | null;
  smoothed: number;
  clamped: boolean;
}

/** Simulated finish-position distribution from the Monte-Carlo runs. */
export interface SimDistribution {
  /** Share of simulated races this driver did not finish */
  p_dnf: number;
  /** Probability of finishing at position i for i = 1..N, where N is the field size (histogram length; 22 cars in 2026) */
  histogram: number[];
  percentiles: {
    p10: number | null;
    p25: number | null;
    p50: number | null;
    p75: number | null;
    p90: number | null;
  };
}

/** One learned-model input for a driver (feature lineage). */
export interface MlInput {
  feature: string;
  label: string;
  source: string;
  /** Raw value; null when missing */
  value?: number | null;
  /** Value actually fed to the model */
  model_input: number;
  imputed: boolean;
  fill?: 'training_median' | 'fallback_constant' | null;
  used_by_model: boolean;
}

/** Per-driver transparency block: how the expected position was made. */
export interface DriverExplanation {
  /** 'baseline' = deterministic only, 'blend' = XGBoost 70/30 mixed in */
  basis: 'baseline' | 'blend';
  /** Baseline pace-index in [0, 1] (lower = better) */
  score?: number | null;
  /** Expected position from the pure baseline model */
  raw_baseline_position?: number | null;
  /** Expected position from the XGBoost artifact (when blended) */
  ml_position?: number | null;
  score_composition: ScoreComponent[];
  dnf: DnfDetail;
  sim: SimDistribution;
  /** Learned-model input lineage; null/absent when the learned model was not used */
  ml_inputs?: MlInput[] | null;
}

/** Lap counts backing each pace feature — data lineage per driver. */
export interface DataQuality {
  quali_laps: number;
  practice_laps: number;
  longrun_laps: number;
  practice_session_count?: number;
  sprint_weekend?: boolean | null;
  /** Lineage of grid_position: e.g. 'starting_grid', 'qualifying_result', 'qualifying_lap_order'; null when no grid is known */
  grid_source?: string | null;
}

/** Race-level transparency trace of the prediction engine. */
export interface EngineTrace {
  model_source: string;
  ml_used: boolean;
  blend?: { ml: number; baseline: number } | null;
  mode: 'dry' | 'rain';
  weights: Record<string, number>;
  sigma: number;
  chaos: { min: number; max: number };
  mc_runs: number;
  seed: number;
  dnf_base_rate: number;
  dnf_shrink_prior: number;
}

export interface PredictionContext {
  circuit?: string | null;
  country?: string | null;
  location?: string | null;
  date?: string | null;
  /** True when conditions were majority-wet in practice or qualifying (pre-race sessions only; race-session weather is never used) */
  rain: boolean;
  air_temp?: number | null;
  track_temp?: number | null;
  /** e.g. "xgboost + baseline blend" or "deterministic baseline" */
  model_source: string;
  /** Weather samples aggregated from pre-race sessions only (never the Race) */
  weather_samples?: number | null;
  /** Names of the pre-race sessions that fed the weather summary */
  weather_sessions?: string[] | null;
  /** True if the weekend included a sprint format */
  sprint_weekend?: boolean;
  /** Practice sessions that contributed data */
  practice_sessions?: string[] | null;
  /** Note on practice data availability */
  practice_note?: string | null;
  /** Origin of the race-wide grid: 'starting_grid' (official), 'qualifying_result' or 'qualifying_lap_order'; null when unknown */
  grid_source?: 'starting_grid' | 'qualifying_result' | 'qualifying_lap_order' | null;
  /** True when the grid is not the official starting_grid (penalties / pit-lane starts may be missing) */
  grid_provisional?: boolean | null;
  /** Engine trace (weights, blend, simulation parameters) */
  engine?: EngineTrace | null;
}

/** One driver's race prediction (identity fields + model output). */
export interface DriverPrediction {
  driver_number: number;
  name_acronym: string;
  full_name?: string;
  team_name: string;
  team_colour: string;
  headshot_url?: string;
  country_code?: string;

  /* Features */
  grid_position?: number;
  quali_delta?: number;
  practice_delta?: number;
  long_run_delta?: number;
  track_races?: number;
  track_avg_finish?: number;
  track_best?: number;
  form_avg_finish?: number;
  /** Raw per-season DNF share (unsmoothed) and the number of races it is based on */
  dnf_rate?: number;
  dnf_races?: number;
  /** DNF probability as actually used by the Monte-Carlo simulation (smoothed) */
  dnf_risk?: number;
  /** Lap counts behind each pace feature (when provided by the backend) */
  data_quality?: DataQuality;

  /* Model output */
  predicted_position: number;
  p_win: number;
  p_podium: number;
  p_points: number;
  expected_points: number;
  /** Short human-readable drivers of this prediction, most influential first */
  top_factors: string[];
  /** Full transparency block (Engine Room) */
  explanation?: DriverExplanation;
}

export interface RacePrediction {
  context: PredictionContext;
  predictions: DriverPrediction[];
}

/* ---------------------- Season review (backtest) ---------------------- */

export interface ReviewMetrics {
  spearman: number | null;
  mae_rank: number | null;
  top3: number | null;
}

export interface ReviewResult {
  /** Official classified position; null if not classified */
  position: number | null;
  status: 'classified' | 'not_classified' | 'dns' | 'dsq' | 'no_result';
  laps: number | null;
}

export interface ReviewDriver {
  driver_number: number;
  name_acronym: string;
  full_name: string | null;
  team_name: string | null;
  team_colour: string | null;
  grid_position: number | null;
  /** Served blend: rank among all starters */
  predicted_rank: number;
  baseline_rank: number;
  /** Simulated probabilities, not observed frequencies */
  p_win: number;
  p_podium: number;
  p_points: number;
  actual: ReviewResult;
}

export interface ReviewRace {
  round: number;
  circuit: string;
  country: string | null;
  date: string;
  rain: boolean;
  grid_source: string | null;
  grid_provisional: boolean;
  /** Keys: blend, baseline, naive (finish = grid) */
  metrics: Record<string, ReviewMetrics>;
  drivers: ReviewDriver[];
}

export interface ReviewMiss {
  round: number;
  circuit: string;
  name_acronym: string;
  team_colour: string | null;
  /** Rank among all starters */
  predicted_rank: number;
  /** Predicted order among the classified drivers only */
  expected_rank: number;
  actual_position: number;
  /** Result minus predicted order among classified drivers */
  error: number;
}

export interface ReviewDriverSummary {
  name_acronym: string;
  races: number;
  mean_abs_error: number;
  /** Negative: finished better than predicted */
  mean_error: number;
}

export interface ReviewSummary {
  races: number;
  /** Races with a classified winner (denominator of winner_hits) */
  winner_races: number;
  metrics: Record<string, ReviewMetrics>;
  /** Races whose winner was ranked first: blend, baseline, grid_p1 */
  winner_hits: Record<string, number>;
  biggest_misses: ReviewMiss[];
  drivers: ReviewDriverSummary[];
}

export interface SeasonReview {
  year: number;
  generated_at: string;
  data_fetched_at: string;
  protocol: {
    trained_on: number[];
    feature_set: string;
    blend: Record<string, number>;
    simulations: number;
    grid: string;
    reproduces_eval_report: boolean;
  };
  skipped: { circuit: string; date: string; reason: string }[];
  summary: ReviewSummary;
  races: ReviewRace[];
}
