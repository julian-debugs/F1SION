/**
 * Pure derivations for the "how this prediction came about" view.
 * Everything is computed from values the API returned; missing stays missing.
 */
import type { DriverPrediction, PredictionContext } from '../types/f1';

export type StepStatus = 'ok' | 'partial' | 'unavailable';

export interface FeatureCoverage {
  key: string;
  label: string;
  present: number;
  missing: number;
  total: number;
}

export interface LapStats {
  key: 'quali_laps' | 'practice_laps' | 'longrun_laps';
  label: string;
  /** Drivers that carry a data_quality block with a numeric value */
  reported: number;
  /** Drivers without a data_quality block (unknown, not zero) */
  unreported: number;
  min: number | null;
  median: number | null;
  max: number | null;
  zeroLapDrivers: number;
}

export interface PipelineStep {
  id: 'raw' | 'features' | 'baseline' | 'learned' | 'blend' | 'montecarlo' | 'output';
  status: StepStatus;
}

const isNum = (v: unknown): v is number => typeof v === 'number' && Number.isFinite(v);

const FEATURES: { key: string; label: string; get: (d: DriverPrediction) => unknown }[] = [
  { key: 'grid_position', label: 'Grid position', get: (d) => d.grid_position },
  { key: 'quali_delta', label: 'Qualifying delta', get: (d) => d.quali_delta },
  { key: 'practice_delta', label: 'Practice delta', get: (d) => d.practice_delta },
  { key: 'long_run_delta', label: 'Long-run delta', get: (d) => d.long_run_delta },
  { key: 'track_avg_finish', label: 'Track history', get: (d) => d.track_avg_finish },
  { key: 'form_avg_finish', label: 'Recent form', get: (d) => d.form_avg_finish },
  { key: 'dnf_rate', label: 'DNF rate', get: (d) => d.dnf_rate },
];

/** Present vs missing (null/undefined/NaN) per driver-level feature. */
export function featureCoverage(drivers: DriverPrediction[]): FeatureCoverage[] {
  return FEATURES.map(({ key, label, get }) => {
    const present = drivers.filter((d) => isNum(get(d))).length;
    return { key, label, present, missing: drivers.length - present, total: drivers.length };
  });
}

/** Weather is a race-level feature: present iff pre-race samples were aggregated. */
export function weatherAvailable(context?: PredictionContext | null): boolean {
  return isNum(context?.weather_samples) && (context?.weather_samples ?? 0) > 0;
}

function median(sorted: number[]): number | null {
  if (sorted.length === 0) return null;
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

const LAP_FIELDS: { key: LapStats['key']; label: string }[] = [
  { key: 'quali_laps', label: 'Qualifying laps' },
  { key: 'practice_laps', label: 'Practice laps' },
  { key: 'longrun_laps', label: 'Long-run laps' },
];

/** min / median / max of the lap counts the backend reported, per feature. */
export function lapStats(drivers: DriverPrediction[]): LapStats[] {
  return LAP_FIELDS.map(({ key, label }) => {
    const values = drivers
      .map((d) => d.data_quality?.[key])
      .filter(isNum)
      .sort((a, b) => a - b);
    return {
      key,
      label,
      reported: values.length,
      unreported: drivers.length - values.length,
      min: values.length ? values[0] : null,
      median: median(values),
      max: values.length ? values[values.length - 1] : null,
      zeroLapDrivers: values.filter((v) => v === 0).length,
    };
  });
}

export interface ImputationRow {
  feature: string;
  label: string;
  /** Drivers whose used-by-model input was imputed */
  imputed: number;
  /** Drivers carrying a used-by-model input for this feature */
  total: number;
}

export interface ImputationSummary {
  /** At least one driver carried an ml_inputs block */
  available: boolean;
  rows: ImputationRow[];
  imputed: number;
  total: number;
}

/** Race-level imputation counts. Rows the shipped model ignores are not counted. */
export function imputationSummary(drivers: DriverPrediction[]): ImputationSummary {
  const byFeature = new Map<string, ImputationRow>();
  let available = false;
  let imputed = 0;
  let total = 0;
  for (const d of drivers) {
    const inputs = d.explanation?.ml_inputs;
    if (!inputs) continue;
    available = true;
    for (const m of inputs) {
      if (!m.used_by_model) continue;
      const row = byFeature.get(m.feature) ?? { feature: m.feature, label: m.label, imputed: 0, total: 0 };
      row.total += 1;
      total += 1;
      if (m.imputed) {
        row.imputed += 1;
        imputed += 1;
      }
      byFeature.set(m.feature, row);
    }
  }
  return { available, rows: [...byFeature.values()], imputed, total };
}

/** Status of each pipeline step, derived only from the response. */
export function pipelineSteps(
  drivers: DriverPrediction[],
  context?: PredictionContext | null,
): PipelineStep[] {
  const engine = context?.engine ?? null;
  const hasDrivers = drivers.length > 0;

  const laps = lapStats(drivers);
  const lapGaps = laps.some((l) => l.unreported > 0 || l.zeroLapDrivers > 0);
  const rawStatus: StepStatus = !hasDrivers || !context
    ? 'unavailable'
    : context.grid_provisional === true ||
        !context.grid_source ||
        !(context.practice_sessions && context.practice_sessions.length > 0) ||
        !weatherAvailable(context) ||
        lapGaps
      ? 'partial'
      : 'ok';

  const cov = featureCoverage(drivers);
  const wx = weatherAvailable(context);
  const anyValue = cov.some((c) => c.present > 0) || wx;
  const allFull = hasDrivers && wx && cov.every((c) => c.missing === 0);
  const featStatus: StepStatus = !anyValue ? 'unavailable' : allFull ? 'ok' : 'partial';

  const mlUsed = engine?.ml_used === true;
  const anyImputed = imputationSummary(drivers).imputed > 0;
  return [
    { id: 'raw', status: rawStatus },
    { id: 'features', status: featStatus },
    { id: 'baseline', status: engine ? 'ok' : 'unavailable' },
    { id: 'learned', status: !engine ? 'unavailable' : mlUsed ? (anyImputed ? 'partial' : 'ok') : 'unavailable' },
    { id: 'blend', status: mlUsed && engine?.blend ? 'ok' : 'unavailable' },
    { id: 'montecarlo', status: engine ? 'ok' : 'unavailable' },
    { id: 'output', status: hasDrivers ? 'ok' : 'unavailable' },
  ];
}
