import { describe, expect, it } from 'vitest';
import type { DriverPrediction, EngineTrace, MlInput, PredictionContext } from '../types/f1';
import { featureCoverage, imputationSummary, lapStats, pipelineSteps, weatherAvailable } from './pipeline';

const drv = (over: Partial<DriverPrediction> = {}): DriverPrediction => ({
  driver_number: 1,
  name_acronym: 'AAA',
  team_name: 'T',
  team_colour: '#fff',
  predicted_position: 1,
  p_win: 0.1,
  p_podium: 0.2,
  p_points: 0.5,
  expected_points: 5,
  top_factors: [],
  ...over,
});

const engine: EngineTrace = {
  model_source: 'deterministic baseline',
  ml_used: false,
  blend: null,
  mode: 'dry',
  weights: { quali_delta: 1 },
  sigma: 3,
  chaos: { min: 0.5, max: 1.5 },
  mc_runs: 1000,
  seed: 1,
  dnf_base_rate: 0.08,
  dnf_shrink_prior: 5,
};

const ctx = (over: Partial<PredictionContext> = {}): PredictionContext => ({
  rain: false,
  model_source: 'deterministic baseline',
  ...over,
});

const status = (steps: ReturnType<typeof pipelineSteps>, id: string) =>
  steps.find((s) => s.id === id)?.status;

describe('featureCoverage', () => {
  it('handles an empty list', () => {
    const cov = featureCoverage([]);
    expect(cov.every((c) => c.present === 0 && c.missing === 0 && c.total === 0)).toBe(true);
  });
  it('counts all-missing as missing', () => {
    const cov = featureCoverage([drv(), drv()]);
    expect(cov.every((c) => c.present === 0 && c.missing === 2)).toBe(true);
  });
  it('counts mixed values; zero is a value, NaN/null are not', () => {
    const cov = featureCoverage([
      drv({ quali_delta: 0, grid_position: 1 }),
      drv({ quali_delta: Number.NaN }),
      drv({ quali_delta: undefined }),
    ]);
    expect(cov.find((c) => c.key === 'quali_delta')).toMatchObject({ present: 1, missing: 2 });
    expect(cov.find((c) => c.key === 'grid_position')).toMatchObject({ present: 1, missing: 2 });
  });
});

describe('lapStats', () => {
  it('returns nulls for an empty list', () => {
    const s = lapStats([]);
    expect(s[0]).toMatchObject({ reported: 0, unreported: 0, min: null, median: null, max: null });
  });
  it('treats missing data_quality as unreported, not zero', () => {
    const s = lapStats([drv()]);
    expect(s[0]).toMatchObject({ reported: 0, unreported: 1, zeroLapDrivers: 0, min: null });
  });
  it('computes min/median/max and zero-lap drivers', () => {
    const dq = (q: number) => ({ quali_laps: q, practice_laps: 0, longrun_laps: 0 });
    const s = lapStats([
      drv({ data_quality: dq(0) }),
      drv({ data_quality: dq(4) }),
      drv({ data_quality: dq(10) }),
      drv({ data_quality: dq(6) }),
    ]);
    expect(s[0]).toMatchObject({ min: 0, median: 5, max: 10, zeroLapDrivers: 1, reported: 4 });
  });
});

describe('weatherAvailable', () => {
  it('requires a positive sample count', () => {
    expect(weatherAvailable(undefined)).toBe(false);
    expect(weatherAvailable(ctx({ weather_samples: 0 }))).toBe(false);
    expect(weatherAvailable(ctx({ weather_samples: 12 }))).toBe(true);
  });
});

describe('pipelineSteps', () => {
  it('marks everything unavailable for no drivers and no engine', () => {
    const steps = pipelineSteps([], ctx());
    expect(steps.every((s) => s.status === 'unavailable')).toBe(true);
  });
  it('handles a missing context', () => {
    const steps = pipelineSteps([drv()], null);
    expect(status(steps, 'raw')).toBe('unavailable');
    expect(status(steps, 'baseline')).toBe('unavailable');
    expect(status(steps, 'output')).toBe('ok');
  });
  it('missing engine: engine steps unavailable, features partial/unavailable from data', () => {
    const steps = pipelineSteps([drv({ quali_delta: 0.1 })], ctx({ engine: null }));
    expect(status(steps, 'montecarlo')).toBe('unavailable');
    expect(status(steps, 'features')).toBe('partial');
  });
  it('baseline-only engine: learned and blend unavailable', () => {
    const steps = pipelineSteps([drv()], ctx({ engine }));
    expect(status(steps, 'baseline')).toBe('ok');
    expect(status(steps, 'learned')).toBe('unavailable');
    expect(status(steps, 'blend')).toBe('unavailable');
  });
  it('blend engine: learned and blend ok', () => {
    const e = { ...engine, ml_used: true, blend: { ml: 0.7, baseline: 0.3 } };
    const steps = pipelineSteps([drv()], ctx({ engine: e }));
    expect(status(steps, 'learned')).toBe('ok');
    expect(status(steps, 'blend')).toBe('ok');
  });
  it('provisional grid makes raw data partial; complete data is ok', () => {
    const full = drv({
      grid_position: 1, quali_delta: 0, practice_delta: 0, long_run_delta: 0,
      track_avg_finish: 3, form_avg_finish: 3, dnf_rate: 0,
      data_quality: { quali_laps: 5, practice_laps: 20, longrun_laps: 10 },
    });
    const base = ctx({
      grid_source: 'starting_grid', practice_sessions: ['Practice 1'],
      weather_samples: 10, engine,
    });
    const ok = pipelineSteps([full], base);
    expect(status(ok, 'raw')).toBe('ok');
    expect(status(ok, 'features')).toBe('ok');
    const prov = pipelineSteps([full], { ...base, grid_provisional: true });
    expect(status(prov, 'raw')).toBe('partial');
  });
});

const mlIn = (over: Partial<MlInput> = {}): MlInput => ({
  feature: 'quali_delta',
  label: 'Qualifying delta',
  source: 'qualifying',
  value: 0.1,
  model_input: 0.1,
  imputed: false,
  used_by_model: true,
  ...over,
});

const withInputs = (inputs: MlInput[] | null | undefined): DriverPrediction =>
  drv({
    // Minimal explanation stub: only ml_inputs is read by the derivation under test
    explanation: { ml_inputs: inputs } as unknown as DriverPrediction['explanation'],
  });

describe('imputationSummary', () => {
  it('is unavailable without ml_inputs', () => {
    const s = imputationSummary([drv(), withInputs(null)]);
    expect(s).toMatchObject({ available: false, imputed: 0, total: 0, rows: [] });
  });
  it('counts zero imputed', () => {
    const s = imputationSummary([withInputs([mlIn()]), withInputs([mlIn()])]);
    expect(s).toMatchObject({ available: true, imputed: 0, total: 2 });
    expect(s.rows[0]).toMatchObject({ feature: 'quali_delta', imputed: 0, total: 2 });
  });
  it('counts imputed per feature and overall', () => {
    const s = imputationSummary([
      withInputs([mlIn(), mlIn({ feature: 'form', label: 'Form', value: null, imputed: true, fill: 'training_median' })]),
      withInputs([mlIn({ imputed: true, value: null, fill: 'fallback_constant' }), mlIn({ feature: 'form', label: 'Form' })]),
    ]);
    expect(s.imputed).toBe(2);
    expect(s.total).toBe(4);
    expect(s.rows.find((r) => r.feature === 'form')).toMatchObject({ imputed: 1, total: 2 });
  });
  it('ignores features the model does not use', () => {
    const s = imputationSummary([withInputs([mlIn({ feature: 'x', imputed: true, used_by_model: false }), mlIn()])]);
    expect(s).toMatchObject({ imputed: 0, total: 1 });
    expect(s.rows.map((r) => r.feature)).toEqual(['quali_delta']);
  });
});

describe('pipelineSteps learned status with imputation', () => {
  const e = { ...engine, ml_used: true, blend: { ml: 0.7, baseline: 0.3 } };
  it('is partial when a used input was imputed', () => {
    const steps = pipelineSteps([withInputs([mlIn({ imputed: true, value: null, fill: 'training_median' })])], ctx({ engine: e }));
    expect(status(steps, 'learned')).toBe('partial');
  });
  it('stays ok when only an unused input was imputed', () => {
    const steps = pipelineSteps([withInputs([mlIn({ imputed: true, used_by_model: false })])], ctx({ engine: e }));
    expect(status(steps, 'learned')).toBe('ok');
  });
  it('stays unavailable when the model was not used', () => {
    const steps = pipelineSteps([withInputs([mlIn({ imputed: true })])], ctx({ engine }));
    expect(status(steps, 'learned')).toBe('unavailable');
  });
});
