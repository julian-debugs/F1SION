/**
 * F1SION API client.
 * Provides typed asynchronous methods to interact with the FastAPI backend.
 */

import { Driver, DriverLap, DriverTrajectory, Health, LapTelemetry, RacePrediction, SeasonReview, Session, StrategyAnalysis, StrategyChange, StrategySimulation, TrackLayout } from '../types/f1';

const API_BASE = '/api';

export async function fetchSessions(year: number = 2024, sessionType?: string): Promise<Session[]> {
  const params = new URLSearchParams({ year: year.toString() });
  if (sessionType) {
    params.append('session_type', sessionType);
  }
  const res = await fetch(`${API_BASE}/sessions?${params.toString()}`);
  if (!res.ok) {
    throw new Error(`Failed to fetch sessions: ${res.statusText}`);
  }
  return res.json();
}

export async function fetchTrackLayout(sessionKey: number): Promise<TrackLayout> {
  const res = await fetch(`${API_BASE}/sessions/${sessionKey}/track`);
  if (!res.ok) {
    throw new Error(`Failed to fetch track layout for session ${sessionKey}: ${res.statusText}`);
  }
  return res.json();
}

export async function fetchDrivers(sessionKey: number): Promise<Driver[]> {
  const res = await fetch(`${API_BASE}/sessions/${sessionKey}/drivers`);
  if (!res.ok) {
    throw new Error(`Failed to fetch drivers for session ${sessionKey}: ${res.statusText}`);
  }
  return res.json();
}

export async function fetchDriverLap(sessionKey: number, driverNumber: number): Promise<DriverLap> {
  const res = await fetch(`${API_BASE}/sessions/${sessionKey}/drivers/${driverNumber}/lap`);
  if (!res.ok) {
    throw new Error(`Failed to fetch lap for driver ${driverNumber}: ${res.statusText}`);
  }
  return res.json();
}

export async function fetchDriverTrajectory(sessionKey: number, driverNumber: number): Promise<DriverTrajectory> {
  const res = await fetch(`${API_BASE}/sessions/${sessionKey}/drivers/${driverNumber}/trajectory`);
  if (!res.ok) {
    throw new Error(`Failed to fetch trajectory for driver ${driverNumber}: ${res.statusText}`);
  }
  return res.json();
}

export async function fetchLapTelemetry(sessionKey: number, driverNumber: number): Promise<LapTelemetry> {
  const res = await fetch(`${API_BASE}/sessions/${sessionKey}/drivers/${driverNumber}/telemetry`);
  if (!res.ok) {
    const body = await res.json().catch(() => null);
    throw new Error(typeof body?.detail === 'string' ? body.detail : `Failed to fetch telemetry: ${res.statusText}`);
  }
  return res.json();
}

/** Raw lap record from /sessions/{key}/laps */
interface RawLap {
  driver_number: number;
  lap_duration?: number | null;
  duration_sector_1?: number | null;
  duration_sector_2?: number | null;
  duration_sector_3?: number | null;
  compound?: string;
  date_start?: string;
}

/**
 * Returns a map from driver_number → fastest lap duration for the whole session.
 * Uses the already-cached /laps endpoint (no extra network round-trip in most cases).
 */
export async function fetchFastestLapPerDriver(
  sessionKey: number
): Promise<Map<number, number>> {
  const res = await fetch(`${API_BASE}/sessions/${sessionKey}/laps`);
  if (!res.ok) return new Map();

  const laps: RawLap[] = await res.json();
  const fastest = new Map<number, number>();

  for (const lap of laps) {
    if (!lap.lap_duration || lap.lap_duration <= 0) continue;
    const existing = fastest.get(lap.driver_number);
    if (existing === undefined || lap.lap_duration < existing) {
      fastest.set(lap.driver_number, lap.lap_duration);
    }
  }

  return fastest;
}

/** Predicted race outcome for the weekend containing the given session. */
export async function fetchRacePrediction(sessionKey: number): Promise<RacePrediction> {
  const res = await fetch(`${API_BASE}/predictions/race?session_key=${sessionKey}`);
  if (!res.ok) {
    const body = await res.json().catch(() => null);
    // Backend sends a human-readable string `detail`; validation errors send arrays
    const detail = typeof body?.detail === 'string' ? body.detail : null;
    throw new Error(detail || `Prediction failed: ${res.status} ${res.statusText}`);
  }
  return res.json();
}

/** Backtest of a finished season; the error says how to generate it when missing. */
export async function fetchSeasonReview(year: number): Promise<SeasonReview> {
  const res = await fetch(`${API_BASE}/review/season?year=${year}`);
  if (!res.ok) {
    const body = await res.json().catch(() => null);
    throw new Error(typeof body?.detail === 'string' ? body.detail : `Failed to load the season review: ${res.statusText}`);
  }
  return res.json();
}

/** Actual strategies and fitted tyre model of a finished race; check `supported`. */
export async function fetchStrategyRace(sessionKey: number): Promise<StrategyAnalysis> {
  const res = await fetch(`${API_BASE}/strategy/race?session_key=${sessionKey}`);
  if (!res.ok) {
    const body = await res.json().catch(() => null);
    throw new Error(typeof body?.detail === 'string' ? body.detail : `Failed to load the race analysis: ${res.status} ${res.statusText}`);
  }
  return res.json();
}

/** Hypothetical scenario; a refused strategy throws the backend's readable reason. */
export async function simulateStrategy(
  sessionKey: number,
  changes: StrategyChange[],
  signal?: AbortSignal
): Promise<StrategySimulation> {
  const res = await fetch(`${API_BASE}/strategy/simulate`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ session_key: sessionKey, changes }),
    signal,
  });
  if (!res.ok) {
    const body = await res.json().catch(() => null);
    // Refused strategies send a string `detail`; malformed input sends an array
    throw new Error(typeof body?.detail === 'string' ? body.detail : `Simulation failed: ${res.status} ${res.statusText}`);
  }
  return res.json();
}

/** Backend health, including whether the UI shutdown action is enabled. */
export async function fetchHealth(): Promise<Health> {
  const res = await fetch(`${API_BASE}/health`);
  if (!res.ok) {
    throw new Error(`Health check failed: ${res.statusText}`);
  }
  return res.json();
}

/**
 * Stops the local dev session. Rejects on non-2xx (e.g. 403 when disabled);
 * on a network error, /health is polled (~3s); unreachable confirms the stop.
 */
export async function shutdownServer(): Promise<void> {
  let res: Response;
  try {
    res = await fetch(`${API_BASE}/shutdown`, {
      method: 'POST',
      headers: { 'X-F1SION-Action': 'shutdown' },
    });
  } catch {
    // Connection dropped: confirm the backend is really gone before claiming success.
    const deadline = Date.now() + 3000;
    while (Date.now() < deadline) {
      try {
        await fetch(`${API_BASE}/health`, { cache: 'no-store' });
      } catch {
        return; // health unreachable -> shutdown confirmed
      }
      await new Promise((r) => setTimeout(r, 300));
    }
    throw new Error('Could not confirm shutdown');
  }
  if (!res.ok) {
    const detail = await res.json().catch(() => null);
    throw new Error(detail?.detail || `Shutdown failed: ${res.statusText}`);
  }
}
