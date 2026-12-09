import React, { memo, useId, useMemo, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  CircleDashed,
  CircleMinus,
  Workflow,
} from 'lucide-react';
import type { DriverPrediction, PredictionContext } from '../types/f1';
import {
  featureCoverage,
  imputationSummary,
  lapStats,
  pipelineSteps,
  weatherAvailable,
  type PipelineStep,
  type StepStatus,
} from '../utils/pipeline';
import { BLOCK, ICON, T_CAPTION, T_TITLE, WARN_BADGE } from './detailStyles';

/* Category tags keep actual results, predictions, simulations and
   hypotheticals visually distinct. Each carries a text label. */
type Category = 'DATA' | 'MODEL PREDICTION' | 'SIMULATION';

const CATEGORY_STYLE: Record<Category, string> = {
  DATA: 'text-zinc-300 border-white/[0.12] bg-white/[0.04]',
  'MODEL PREDICTION': 'text-sky-200 border-sky-400/30 bg-sky-500/[0.08]',
  SIMULATION: 'text-violet-200 border-violet-400/30 bg-violet-500/[0.08]',
};

const STATUS_META: Record<StepStatus, { label: string; cls: string; Icon: typeof CheckCircle2 }> = {
  ok: { label: 'OK', cls: 'text-emerald-300 border-emerald-500/30', Icon: CheckCircle2 },
  partial: { label: 'PARTIAL', cls: 'text-amber-300 border-amber-500/30', Icon: CircleDashed },
  unavailable: { label: 'UNAVAILABLE', cls: 'text-zinc-400 border-white/[0.12]', Icon: CircleMinus },
};

const SOURCE_LABEL: Record<string, string> = {
  starting_grid: 'official starting grid',
  qualifying_result: 'qualifying result',
  qualifying_lap_order: 'qualifying lap order',
};

const WEIGHT_LABELS: Record<string, string> = {
  quali_delta: 'Qualifying pace',
  practice_delta: 'Practice pace',
  long_run_delta: 'Long-run pace',
  track_avg_finish: 'Track history',
  form_avg_finish: 'Recent form',
};

function Imputation({ drivers }: { drivers: DriverPrediction[] }) {
  const imp = useMemo(() => imputationSummary(drivers), [drivers]);
  if (!imp.available) {
    return (
      <p className="text-body text-zinc-400">
        No learned-model inputs in this response, so no imputation applies.
      </p>
    );
  }
  return (
    <div className="space-y-1.5">
      <p className="text-body text-zinc-300 tabular-nums">
        {imp.imputed} of {imp.total} model inputs imputed
      </p>
      <ul className="space-y-1" aria-label="Imputed model inputs per feature">
        {imp.rows.map((r) => (
          <li key={r.feature} className="flex items-baseline justify-between gap-3 text-body">
            <span className="font-medium text-zinc-400 min-w-0 truncate">{r.label}</span>
            <span className="shrink-0 font-mono tabular-nums text-zinc-200">
              {r.imputed}/{r.total} drivers
              {r.imputed > 0 && (
                <span className={`ml-1 px-1 text-caption font-semibold ${WARN_BADGE}`}>IMPUTED</span>
              )}
            </span>
          </li>
        ))}
      </ul>
      <p className={T_CAPTION}>
        Imputed values go to the learned model only. Rows the shipped model ignores are not counted.
      </p>
    </div>
  );
}

const num = (v: number | null): string => (v == null ? '—' : String(v));
const pctStr = (v: number) => `${(v * 100).toFixed(0)}%`;

function Row({ k, children }: { k: string; children: React.ReactNode }) {
  return (
    <div className="flex items-baseline justify-between gap-3 text-body">
      <span className="shrink-0 font-medium text-zinc-400">{k}</span>
      <span className="text-right font-medium text-zinc-200 min-w-0 break-words">{children}</span>
    </div>
  );
}

function Step({
  index,
  title,
  category,
  status,
  children,
}: {
  index: number;
  title: string;
  category: Category;
  status: StepStatus;
  children: React.ReactNode;
}) {
  const { label, cls, Icon } = STATUS_META[status];
  return (
    <li className={`${BLOCK} p-3 space-y-2`}>
      <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
        <span className="font-mono text-caption text-zinc-400 tabular-nums">{String(index).padStart(2, '0')}</span>
        <h4 className={T_TITLE}>{title}</h4>
        <span className={`px-1.5 py-0.5 rounded border text-caption font-semibold ${CATEGORY_STYLE[category]}`}>
          {category}
        </span>
        <span
          className={`ml-auto inline-flex items-center gap-1 px-1.5 py-0.5 rounded border text-caption font-semibold ${cls}`}
          aria-label={`Step status: ${label.toLowerCase()}`}
        >
          <Icon size={ICON.sm} aria-hidden="true" />
          {label}
        </span>
      </div>
      {children}
    </li>
  );
}

function RawData({ context, drivers }: { context: PredictionContext; drivers: DriverPrediction[] }) {
  const laps = useMemo(() => lapStats(drivers), [drivers]);
  const practice = context.practice_sessions ?? [];
  const weather = context.weather_sessions ?? [];
  return (
    <div className="space-y-1.5">
      <Row k="Practice sessions">{practice.length ? practice.join(', ') : 'n/a'}</Row>
      <Row k="Weather sessions">{weather.length ? weather.join(', ') : 'n/a'}</Row>
      <Row k="Grid source">
        {context.grid_source ? `${SOURCE_LABEL[context.grid_source] ?? context.grid_source}` : 'n/a'}
      </Row>
      <Row k="Sprint weekend">
        {context.sprint_weekend == null ? 'n/a' : context.sprint_weekend ? 'yes' : 'no'}
      </Row>
      {context.grid_provisional === true && (
        <div
          role="note"
          className={`flex items-start gap-1.5 px-2 py-1.5 text-caption ${WARN_BADGE}`}
        >
          <AlertTriangle size={ICON.sm} className="shrink-0 mt-0.5 text-amber-400" aria-hidden="true" />
          Provisional grid: not the official starting grid, so penalties and pit-lane starts may be missing.
        </div>
      )}
      {context.practice_note && <p className="text-caption text-zinc-400">{context.practice_note}</p>}
      <div className="overflow-x-auto pt-1">
        <table className="w-full text-body">
          <caption className="sr-only">Lap counts across drivers, from the data-quality block</caption>
          <thead>
            <tr className="text-left text-caption uppercase tracking-wide text-zinc-400">
              <th scope="col" className="font-semibold pr-2 pb-1">Laps</th>
              <th scope="col" className="font-semibold px-2 pb-1 text-right">Min</th>
              <th scope="col" className="font-semibold px-2 pb-1 text-right">Med</th>
              <th scope="col" className="font-semibold px-2 pb-1 text-right">Max</th>
              <th scope="col" className="font-semibold px-2 pb-1 text-right">0 laps</th>
              <th scope="col" className="font-semibold pl-2 pb-1 text-right">No data</th>
            </tr>
          </thead>
          <tbody className="font-mono tabular-nums text-zinc-200">
            {laps.map((l) => (
              <tr key={l.key} className="border-t border-white/[0.07]">
                <th scope="row" className="font-sans font-medium text-left text-zinc-400 pr-2 py-1 whitespace-nowrap">
                  {l.label}
                </th>
                <td className="px-2 text-right">{num(l.min)}</td>
                <td className="px-2 text-right">{num(l.median)}</td>
                <td className="px-2 text-right">{num(l.max)}</td>
                <td className="px-2 text-right">{l.reported ? l.zeroLapDrivers : '—'}</td>
                <td className="pl-2 text-right">{l.unreported}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function Features({ context, drivers }: { context?: PredictionContext | null; drivers: DriverPrediction[] }) {
  const cov = useMemo(() => featureCoverage(drivers), [drivers]);
  const wx = weatherAvailable(context);
  return (
    <ul className="space-y-1" aria-label="Feature coverage across drivers">
      {cov.map((c) => (
        <li key={c.key} className="flex items-center gap-2 text-body">
          <span className="w-28 sm:w-36 shrink-0 font-medium text-zinc-400 truncate">{c.label}</span>
          <div className="flex-1 h-1.5 rounded-full bg-white/[0.04] overflow-hidden" aria-hidden="true">
            <div
              className="h-full rounded-full bg-zinc-300/70"
              style={{ width: c.total ? `${(c.present / c.total) * 100}%` : '0%' }}
            />
          </div>
          <span className="shrink-0 font-mono tabular-nums text-zinc-200 text-right">
            {c.present}/{c.total}
            {c.missing > 0 && <span className="text-amber-300"> · {c.missing} missing</span>}
          </span>
        </li>
      ))}
      <li className="flex items-center gap-2 text-body">
        <span className="w-28 sm:w-36 shrink-0 font-medium text-zinc-400">Weather</span>
        <span className="font-mono text-zinc-200">
          {wx ? `race-level · ${context?.weather_samples?.toLocaleString()} samples` : 'missing'}
        </span>
      </li>
    </ul>
  );
}

export const PredictionPipeline = memo(function PredictionPipeline({
  context,
  drivers,
}: {
  context: PredictionContext;
  drivers: DriverPrediction[];
}) {
  const [open, setOpen] = useState(false);
  const panelId = useId();
  const engine = context.engine ?? null;
  const steps = useMemo(() => pipelineSteps(drivers, context), [drivers, context]);
  const st = (id: PipelineStep['id']): StepStatus => steps.find((s) => s.id === id)?.status ?? 'unavailable';
  const summary = steps.filter((s) => s.status === 'ok').length;
  const weights = engine ? Object.entries(engine.weights) : [];

  return (
    <section
      aria-label="How this prediction came about"
      className={`shrink-0 ${BLOCK}`}
    >
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        aria-expanded={open}
        aria-controls={panelId}
        className="w-full flex items-center gap-2 px-3 py-3 text-left text-title font-semibold text-zinc-300 uppercase tracking-wide rounded-xl transition-colors hover:bg-white/[0.04] focus:outline-none focus-visible:ring-2 focus-visible:ring-white/40"
      >
        <Workflow size={ICON.md} className="shrink-0 text-zinc-400" aria-hidden="true" />
        <span className="min-w-0">How this prediction came about</span>
        <span className={`ml-auto shrink-0 normal-case font-normal tracking-normal ${T_CAPTION}`}>
          <span className="font-mono tabular-nums">{summary}/{steps.length}</span> steps ok
        </span>
        <ChevronDown
          size={ICON.md}
          aria-hidden="true"
          className={`shrink-0 transition-transform duration-200 ${open ? 'rotate-180' : ''}`}
        />
      </button>

      {open && (
        <div
          id={panelId}
          className="px-3 pb-3 space-y-2 max-h-[60vh] overflow-y-auto overscroll-contain custom-scrollbar"
        >
          <p className={T_CAPTION}>
            Built only from fields the API returned. Missing values are shown as missing, never filled in.
            Nothing here is an actual race result.
          </p>
          <ol className="space-y-2">
            <Step index={1} title="Raw data" category="DATA" status={st('raw')}>
              <RawData context={context} drivers={drivers} />
            </Step>
            <Step index={2} title="Features" category="DATA" status={st('features')}>
              <Features context={context} drivers={drivers} />
            </Step>
            <Step index={3} title="Baseline" category="MODEL PREDICTION" status={st('baseline')}>
              {engine ? (
                <div className="space-y-1.5">
                  <Row k="Mode">{engine.mode === 'rain' ? 'rain weights' : 'dry weights'}</Row>
                  {weights.map(([f, w]) => (
                    <Row key={f} k={WEIGHT_LABELS[f] ?? f}>
                      <span className="font-mono tabular-nums">{w.toFixed(2)}</span>
                    </Row>
                  ))}
                </div>
              ) : (
                <p className="text-body text-zinc-400">n/a: no engine trace returned.</p>
              )}
            </Step>
            <Step index={4} title="Learned model" category="MODEL PREDICTION" status={st('learned')}>
              <p className="text-body text-zinc-300">
                {!engine
                  ? 'n/a: no engine trace returned.'
                  : engine.ml_used
                    ? `XGBoost artifact used (${engine.model_source}).`
                    : 'Not used. The deterministic baseline served this response.'}
              </p>
              {engine?.ml_used && <Imputation drivers={drivers} />}
            </Step>
            <Step index={5} title="Blend" category="MODEL PREDICTION" status={st('blend')}>
              <p className="text-body text-zinc-300 tabular-nums">
                {engine?.ml_used && engine.blend
                  ? `ML ${pctStr(engine.blend.ml)} · baseline ${pctStr(engine.blend.baseline)}`
                  : 'n/a: no blend applied.'}
              </p>
            </Step>
            <Step index={6} title="Monte-Carlo" category="SIMULATION" status={st('montecarlo')}>
              {engine ? (
                <div className="space-y-1.5">
                  <Row k="Runs">{engine.mc_runs.toLocaleString()}</Row>
                  <Row k="Noise σ">±{engine.sigma.toFixed(1)} positions</Row>
                  <Row k="Chaos range">
                    {engine.chaos.min.toFixed(1)} – {engine.chaos.max.toFixed(1)} × σ
                  </Row>
                  <Row k="Seed">{engine.seed} (fixed, reproducible)</Row>
                  <Row k="DNF base rate">{pctStr(engine.dnf_base_rate)}</Row>
                  <Row k="DNF shrink prior">{engine.dnf_shrink_prior}</Row>
                </div>
              ) : (
                <p className="text-body text-zinc-400">n/a: no engine trace returned.</p>
              )}
            </Step>
            <Step index={7} title="Output" category="MODEL PREDICTION" status={st('output')}>
              <p className="text-body text-zinc-300">
                {drivers.length
                  ? `Win / podium / points probabilities and expected position for ${drivers.length} drivers. `
                  : 'n/a: no drivers returned. '}
                Probabilities come from the simulation; positions are model predictions, not actual results.
              </p>
            </Step>
          </ol>
        </div>
      )}
    </section>
  );
});
