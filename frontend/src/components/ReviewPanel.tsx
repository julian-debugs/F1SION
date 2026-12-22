import React, { useEffect, useMemo, useState } from 'react';
import { AlertTriangle } from 'lucide-react';
import { ReviewDriver, ReviewRace, SeasonReview } from '../types/f1';
import { fetchSeasonReview } from '../services/api';
import { Panel } from './ui/Panel';
import { InfoBubble } from './ui/InfoBubble';
import {
  BLOCK,
  ERROR_BOX,
  HEADING,
  INFO_BADGE,
  T_BODY,
  T_CAPTION,
  T_TITLE,
  T_VALUE,
  WARN_BADGE,
} from './detailStyles';

const REVIEW_YEAR = 2026;
const FALLBACK_COLOUR = '#808080';

const fixed = (v: number | null | undefined, digits = 2) => (v == null ? '—' : v.toFixed(digits));
const percent = (v: number | null | undefined) => (v == null ? '—' : `${Math.round(v * 100)}%`);

/** Order of the rows: classified by result, then retirements and non-starters. */
function byResult(drivers: ReviewDriver[]): ReviewDriver[] {
  const rank = (d: ReviewDriver) =>
    d.actual.position ?? (d.actual.status === 'not_classified' ? 100 - (d.actual.laps ?? 0) / 1000 : 200);
  return [...drivers].sort((a, b) => rank(a) - rank(b) || a.predicted_rank - b.predicted_rank);
}

/** One summary figure: label on top, the model's value, then the comparisons. */
const Figure: React.FC<{ label: string; value: string; others: { name: string; value: string }[] }> = ({
  label,
  value,
  others,
}) => (
  <div className="flex min-w-0 flex-col justify-center px-3 py-1 md:border-l md:border-white/[0.07] first:border-l-0">
    <span className={`${T_CAPTION} block truncate`}>{label}</span>
    <span className="flex flex-wrap items-baseline gap-x-3 min-w-0">
      <span className={`${HEADING} font-mono tabular-nums text-[18px] leading-6`}>{value}</span>
      {others.map((o) => (
        <span key={o.name} className={`${T_CAPTION} font-mono tabular-nums`}>
          {o.name} {o.value}
        </span>
      ))}
    </span>
  </div>
);

/** Predicted rank (ring) joined to the official result (dot) on a 1..N axis. */
const ResultRow: React.FC<{
  driver: ReviewDriver;
  size: number;
  active: boolean;
  dimmed: boolean;
  onActive: (driverNumber: number | null) => void;
}> = ({ driver, size, active, dimmed, onActive }) => {
  const colour = driver.team_colour || FALLBACK_COLOUR;
  const at = (rank: number) => `${((rank - 1) / Math.max(size - 1, 1)) * 100}%`;
  const { position, status } = driver.actual;
  const better = position !== null && position < driver.predicted_rank;
  const line = position === null ? null : { from: Math.min(position, driver.predicted_rank), to: Math.max(position, driver.predicted_rank) };
  const label = position !== null ? `P${position}` : status === 'not_classified' ? 'NC' : status.replace('_', ' ').toUpperCase();
  return (
    <li
      className={`grid grid-cols-[3.25rem_4rem_1fr_3rem_3rem] items-center gap-3 px-2 py-1 border-b border-white/[0.05] last:border-0 transition-opacity duration-150 focus:outline-none ${
        dimmed ? 'opacity-25' : ''
      } ${active ? 'bg-white/[0.05]' : ''}`}
      tabIndex={0}
      onMouseEnter={() => onActive(driver.driver_number)}
      onMouseLeave={() => onActive(null)}
      onFocus={() => onActive(driver.driver_number)}
      onBlur={() => onActive(null)}
      aria-label={`${driver.name_acronym}: predicted P${driver.predicted_rank}, result ${label}`}
    >
      <span
        className={`${T_VALUE} ${position === null ? 'text-amber-300' : ''}`}
        title={status === 'not_classified' ? 'Not classified (retired or too few laps)' : undefined}
      >
        {label}
      </span>
      <span className="flex items-center gap-2 min-w-0">
        <span className="h-4 w-1 rounded-full shrink-0" style={{ backgroundColor: colour }} />
        <span className="text-body font-semibold text-white truncate">{driver.name_acronym}</span>
      </span>
      <span className="relative mx-2 h-4" aria-hidden>
        <span className="absolute inset-x-0 top-1/2 h-px bg-white/[0.07]" />
        {line && line.from !== line.to && (
          <span
            className={`absolute top-1/2 h-0.5 -translate-y-1/2 rounded-full ${better ? 'bg-emerald-400/70' : 'bg-red-400/70'}`}
            style={{ left: at(line.from), width: `calc(${at(line.to)} - ${at(line.from)})` }}
          />
        )}
        <span
          className={`absolute top-1/2 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 bg-[#07080b] text-center font-mono text-[10px] font-bold leading-none text-white ${
            active ? 'z-10 min-w-[1.6rem] px-1 py-0.5' : 'h-3 w-3'
          }`}
          style={{ left: at(driver.predicted_rank), borderColor: colour }}
        >
          {active ? `P${driver.predicted_rank}` : null}
        </span>
        {position !== null && (
          <span
            className={`absolute top-1/2 -translate-x-1/2 -translate-y-1/2 rounded-full text-center font-mono text-[10px] font-bold leading-none text-white ${
              active ? 'z-20 min-w-[1.6rem] px-1 py-1 [text-shadow:0_0_3px_rgba(0,0,0,0.9)]' : 'h-3 w-3'
            }`}
            style={{ left: at(position), backgroundColor: colour }}
          >
            {active ? `P${position}` : null}
          </span>
        )}
      </span>
      <span className={`${T_VALUE} text-right`}>P{driver.predicted_rank}</span>
      <span className={`${T_CAPTION} font-mono tabular-nums text-right`}>{percent(driver.p_win)}</span>
    </li>
  );
};

const RaceDetail: React.FC<{ race: ReviewRace }> = ({ race }) => {
  const rows = useMemo(() => byResult(race.drivers), [race]);
  const [hovered, setHovered] = useState<number | null>(null);
  const { blend, baseline, naive } = race.metrics;
  return (
    <div className="flex h-full min-h-0 flex-col gap-3">
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
        <h2 className={HEADING}>
          Round {race.round} · {race.circuit}
          {race.country ? <span className="font-medium text-zinc-400"> · {race.country}</span> : null}
        </h2>
        <span className={T_CAPTION}>{new Date(race.date).toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric' })}</span>
        {race.rain && <span className={`${INFO_BADGE} px-1.5 text-caption`}>Wet pre-race session</span>}
        {race.grid_provisional && <span className={`${WARN_BADGE} px-1.5 text-caption`}>Provisional grid</span>}
        <span className={`${T_CAPTION} ml-auto font-mono tabular-nums`}>
          Order match (Spearman): model {fixed(blend?.spearman)} · baseline {fixed(baseline?.spearman)} · grid {fixed(naive?.spearman)}
        </span>
      </div>

      <div className={`${BLOCK} flex min-h-0 flex-1 flex-col overflow-hidden`}>
        <div className="grid grid-cols-[3.25rem_4rem_1fr_3rem_3rem] items-end gap-3 px-2 py-1.5 border-b border-white/[0.07]">
          <span className={T_TITLE}>Result</span>
          <span className={T_TITLE}>Driver</span>
          <span className={`${T_CAPTION} flex items-center justify-between mx-2`}>
            <span>P1</span>
            <span className="hidden items-center gap-3 md:flex">
              <span className="flex items-center gap-1">
                <span className="h-2.5 w-2.5 rounded-full border-2 border-zinc-300" /> predicted
              </span>
              <span className="flex items-center gap-1">
                <span className="h-2.5 w-2.5 rounded-full bg-zinc-300" /> result
              </span>
            </span>
            <span>P{rows.length}</span>
          </span>
          <span className={`${T_TITLE} text-right`}>Pred.</span>
          <span className={`${T_TITLE} text-right`} title="Simulated win probability">Win</span>
        </div>
        <ul className="min-h-0 flex-1 overflow-y-auto">
          {rows.map((d) => (
            <ResultRow
              key={d.driver_number}
              driver={d}
              size={rows.length}
              active={hovered === d.driver_number}
              dimmed={hovered !== null && hovered !== d.driver_number}
              onActive={setHovered}
            />
          ))}
        </ul>
      </div>
      <p className={T_CAPTION}>
        Hover a row to see both places. Dot = official result, ring = predicted rank, win = simulated probability (4,000 runs). Green line: finished ahead of
        the prediction, red: behind. Not-classified drivers (NC) are not placed.
      </p>
    </div>
  );
};

export const ReviewPanel: React.FC = () => {
  const [review, setReview] = useState<SeasonReview | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [round, setRound] = useState<number | null>(null);
  const [view, setView] = useState<'races' | 'season'>('races');

  useEffect(() => {
    let cancelled = false;
    fetchSeasonReview(REVIEW_YEAR)
      .then((r) => {
        if (cancelled) return;
        setReview(r);
        setRound(r.races[0]?.round ?? null);
      })
      .catch((e: Error) => !cancelled && setError(e.message));
    return () => {
      cancelled = true;
    };
  }, []);

  if (error) {
    return (
      <div role="alert" className={`${ERROR_BOX} px-4 py-3 text-body flex items-start gap-2`}>
        <AlertTriangle size={14} className="mt-0.5 shrink-0" />
        <span className="break-words">{error}</span>
      </div>
    );
  }
  if (!review) return <p className={T_BODY}>Loading season review…</p>;

  const { summary, protocol } = review;
  const race = review.races.find((r) => r.round === round) ?? review.races[0];
  const m = summary.metrics;
  const hits = summary.winner_hits;
  const trained = `${Math.min(...protocol.trained_on)}–${Math.max(...protocol.trained_on)}`;
  const worst = [...summary.drivers].sort((a, b) => b.mean_error - a.mean_error);

  return (
    <>
      <Panel className="flex flex-wrap items-center gap-x-1 gap-y-1 px-2 py-1 md:flex-nowrap">
        <div className="flex items-center gap-2 px-3">
          <span className={`${INFO_BADGE} px-1.5 text-caption font-semibold`}>BACKTEST</span>
          <span className={`${HEADING} whitespace-nowrap`}>{review.year} season</span>
          <InfoBubble label="About this backtest">
            Not what F1SION showed before each race. The order match compares the prediction with the official finishing order of the drivers who were classified. Every race was predicted again by a model trained on {trained} only,
            so it had never seen {review.year}. Race features use the official starting grid, which includes penalties and
            may be published after a Saturday-night prediction. The results are the official classification. Cancelled
            races are left out.
          </InfoBubble>
        </div>
        <Figure
          label="ORDER MATCH (SPEARMAN)"
          value={fixed(m.blend?.spearman)}
          others={[
            { name: 'baseline', value: fixed(m.baseline?.spearman) },
            { name: 'grid', value: fixed(m.naive?.spearman) },
          ]}
        />
        <Figure
          label="WINNER NAMED"
          value={`${hits.blend ?? 0}/${summary.winner_races}`}
          others={[
            { name: 'baseline', value: `${hits.baseline ?? 0}` },
            { name: 'grid P1', value: `${hits.grid_p1 ?? 0}` },
          ]}
        />
        <Figure
          label="TOP 3 FOUND"
          value={percent(m.blend?.top3)}
          others={[
            { name: 'baseline', value: percent(m.baseline?.top3) },
            { name: 'grid', value: percent(m.naive?.top3) },
          ]}
        />
      </Panel>

      <div className="flex-1 grid grid-cols-1 lg:grid-cols-12 gap-3 min-h-0 overflow-y-auto lg:overflow-hidden">
        <Panel className="h-80 lg:h-auto lg:col-span-4 flex min-h-0 flex-col p-3 gap-2 overflow-hidden">
          <div className="glass-control flex rounded-lg p-1 text-caption font-semibold" role="tablist">
            {(['races', 'season'] as const).map((v) => (
              <button
                key={v}
                role="tab"
                aria-selected={view === v}
                onClick={() => setView(v)}
                className={`flex-1 rounded px-2 py-1 transition-colors ${view === v ? 'bg-white/[0.08] text-white' : 'text-zinc-400 hover:text-zinc-200'}`}
              >
                {v === 'races' ? 'Races' : 'Season highlights'}
              </button>
            ))}
          </div>

          {view === 'races' ? (
            <ul className="min-h-0 flex-1 space-y-1 overflow-y-auto pr-1">
              {review.races.map((r) => {
                const model = r.metrics.blend?.spearman ?? 0;
                const grid = r.metrics.naive?.spearman ?? 0;
                return (
                  <li key={r.round}>
                    <button
                      onClick={() => setRound(r.round)}
                      aria-current={race.round === r.round}
                      className={`w-full rounded-lg border px-2.5 py-1.5 text-left transition-colors focus:outline-none focus-visible:ring-2 focus-visible:ring-white/40 ${
                        race.round === r.round
                          ? 'border-white/[0.2] bg-white/[0.08]'
                          : 'border-white/[0.07] bg-white/[0.02] hover:border-white/[0.12] hover:bg-white/[0.04]'
                      }`}
                    >
                      <span className="flex items-baseline justify-between gap-2">
                        <span className="text-body font-semibold text-white truncate">
                          <span className="font-mono tabular-nums text-zinc-400">R{r.round}</span> {r.circuit}
                        </span>
                        <span className={`${T_CAPTION} font-mono tabular-nums`}>{fixed(r.metrics.blend?.spearman)}</span>
                      </span>
                      {/* Bar = model, tick = finish-equals-grid */}
                      <span className="relative mt-1 block h-1 rounded-full bg-white/[0.06]">
                        <span className="absolute inset-y-0 left-0 rounded-full bg-f1-red" style={{ width: `${Math.max(0, model) * 100}%` }} />
                        <span className="absolute -top-0.5 h-2 w-0.5 bg-white/70" style={{ left: `${Math.max(0, grid) * 100}%` }} />
                      </span>
                    </button>
                  </li>
                );
              })}
              {review.skipped.map((s, i) => (
                <li key={`${i}${s.date}`} className="rounded-lg border border-white/[0.05] px-2.5 py-1.5 text-caption text-zinc-500">
                  {s.circuit} · {s.reason}
                </li>
              ))}
              <li className={`${T_CAPTION} px-1 pt-1`}>Bar: how well the model ordered the field. White tick: if finish = grid.</li>
            </ul>
          ) : (
            <div className="min-h-0 flex-1 space-y-4 overflow-y-auto pr-1">
              <section>
                <h3 className={`${T_TITLE} mb-1`}>Biggest misses</h3>
                <ul className="space-y-1">
                  {summary.biggest_misses.slice(0, 6).map((x) => (
                    <li key={`${x.round}${x.name_acronym}`}>
                      <button
                        onClick={() => {
                          setRound(x.round);
                          setView('races');
                        }}
                        className={`${BLOCK} flex w-full items-center gap-2 px-2.5 py-1.5 text-left hover:border-white/[0.12]`}
                      >
                        <span className="h-4 w-1 rounded-full" style={{ backgroundColor: x.team_colour || FALLBACK_COLOUR }} />
                        <span className="text-body font-semibold text-white">{x.name_acronym}</span>
                        <span className={`${T_CAPTION} truncate`}>{x.circuit}</span>
                        <span className={`${T_VALUE} ml-auto whitespace-nowrap`}>
                          <span title={`Ranked P${x.predicted_rank} among all starters`}>P{x.expected_rank} → P{x.actual_position}</span>
                        </span>
                      </button>
                    </li>
                  ))}
                </ul>
              </section>
              {[
                { title: 'Finished behind the model most often', rows: worst.filter((d) => d.mean_error > 0).slice(0, 3) },
                { title: 'Finished ahead of the model most often', rows: worst.filter((d) => d.mean_error < 0).slice(-3).reverse() },
              ].map((g) => (
                <section key={g.title}>
                  <h3 className={`${T_TITLE} mb-1`}>{g.title}</h3>
                  <ul className="space-y-1">
                    {g.rows.map((d) => (
                      <li key={d.name_acronym} className={`${BLOCK} flex items-center gap-2 px-2.5 py-1.5`}>
                        <span className="text-body font-semibold text-white">{d.name_acronym}</span>
                        <span className={T_CAPTION}>{d.races} races</span>
                        <span className={`${T_VALUE} ml-auto`}>
                          {d.mean_error > 0 ? '+' : ''}
                          {d.mean_error.toFixed(1)} places
                        </span>
                      </li>
                    ))}
                  </ul>
                </section>
              ))}
              <p className={T_CAPTION}>
                Average of result minus predicted order among the drivers who were classified. Only drivers with at least
                five classified races.
              </p>
            </div>
          )}
        </Panel>

        <Panel className="h-[38rem] lg:h-auto lg:col-span-8 min-h-0 p-4 overflow-hidden">{race && <RaceDetail race={race} />}</Panel>
      </div>
    </>
  );
};
