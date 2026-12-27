import { useLayoutEffect, useRef } from 'react';
import { ArrowDown, ArrowUp, Minus, Pencil } from 'lucide-react';
import { StrategyAnalysis, StrategyResultRow, StrategySimulation } from '../../types/f1';
import {
  actualClassification,
  formatPosition,
  formatRaceGap,
  formatRange,
  formatTimeChange,
  formatTimeRange,
  unplacedLabel,
} from '../../utils/strategy';
import { BLOCK, ICON, T_CAPTION, T_TITLE } from '../detailStyles';
import { FALLBACK_COLOUR, FOCUS } from './shared';

const COLUMNS = 'grid grid-cols-[2.25rem_minmax(3rem,1fr)_2.25rem_2.5rem_minmax(3.5rem,1.6fr)_3.5rem] items-center gap-1.5 px-2';

/** Slides rows to their new place when the order changes. */
function useFlip(order: string) {
  const list = useRef<HTMLUListElement>(null);
  const tops = useRef(new Map<string, number>());
  useLayoutEffect(() => {
    const still = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    for (const row of Array.from(list.current?.children ?? []) as HTMLElement[]) {
      const id = row.dataset.id!;
      const before = tops.current.get(id);
      // offsetTop is relative to the list, so scrolling never counts as a move
      if (!still && before !== undefined && before !== row.offsetTop) {
        row.animate([{ transform: `translateY(${before - row.offsetTop}px)` }, { transform: 'none' }], {
          duration: 450,
          easing: 'cubic-bezier(0.2, 0.8, 0.2, 1)',
        });
      }
      tops.current.set(id, row.offsetTop);
    }
  }, [order]);
  return list;
}

function Change({ value }: { value: number | null }) {
  if (value === null) return <span className="text-zinc-500">—</span>;
  const Icon = value > 0 ? ArrowUp : value < 0 ? ArrowDown : Minus;
  const tone = value > 0 ? 'text-emerald-300' : value < 0 ? 'text-red-300' : 'text-zinc-500';
  return (
    <span
      className={`flex items-center gap-0.5 ${tone}`}
      aria-label={value === 0 ? 'no change' : `${value > 0 ? 'gained' : 'lost'} ${Math.abs(value)}`}
    >
      <Icon size={ICON.sm} aria-hidden />
      {value !== 0 && Math.abs(value)}
    </span>
  );
}

/** P10 to P90 bar, nominal position as dot, actual position as tick. */
function Range({ row, size, colour }: { row: StrategyResultRow; size: number; colour: string }) {
  const at = (p: number) => `${((p - 1) / Math.max(size - 1, 1)) * 100}%`;
  if (row.position_p10 === null || row.position_p90 === null || row.new_position === null) {
    return <span className="text-center text-zinc-500">—</span>;
  }
  const text = `Likely ${formatRange(row.position_p10, row.position_p90)}, actual ${formatPosition(row.real_position)}`;
  return (
    <span className="relative mx-1.5 h-4" role="img" aria-label={text} title={text}>
      <span className="absolute inset-x-0 top-1/2 h-px bg-white/[0.12]" />
      <span
        className="absolute top-1/2 h-2 -translate-y-1/2 rounded-full opacity-45"
        style={{ left: `calc(${at(row.position_p10)} - 3px)`, width: `calc(${at(row.position_p90)} - ${at(row.position_p10)} + 6px)`, backgroundColor: colour }}
      />
      {row.real_position !== null && (
        <span className="absolute top-0.5 h-3 w-0.5 -translate-x-1/2 bg-white" style={{ left: at(row.real_position) }} />
      )}
      <span
        className="absolute top-1/2 h-2 w-2 -translate-x-1/2 -translate-y-1/2 rounded-full ring-1 ring-black"
        style={{ left: at(row.new_position), backgroundColor: colour }}
      />
    </span>
  );
}

/** The answer in words, one block per changed driver; denser from the second on. */
export function Headline({ scenario }: { scenario: StrategySimulation }) {
  const edited = scenario.result.filter((r) => r.edited);
  const single = edited.length === 1;
  // within_uncertainty has its own wording below
  const notes = scenario.warnings.filter((w) => w.code !== 'within_uncertainty');
  const shownIds = new Set(edited.map((r) => r.driver_number));
  const note = (w: (typeof notes)[number]) => (
    <p key={`${w.code}${w.driver_number}${w.message}`} className="text-caption text-amber-300">
      {w.message}
    </p>
  );
  return (
    <div className="max-h-44 shrink-0 space-y-1 overflow-y-auto">
      {edited.map((r) => (
        <div key={r.driver_number} className={`${BLOCK} border-dashed px-2.5 ${single ? 'py-1.5' : 'py-1'}`}>
          <p className="flex flex-wrap items-baseline gap-x-2">
            <span className={`${single ? 'text-lg leading-6' : 'text-heading'} font-semibold text-white`}>
              {r.name_acronym ?? r.driver_number}:{' '}
              <span className="font-mono tabular-nums">
                {r.new_position === r.real_position
                  ? `stays ${formatPosition(r.new_position)}`
                  : `${formatPosition(r.real_position)} to ${formatPosition(r.new_position)}`}
              </span>
            </span>
            <span className="text-body text-zinc-300">
              (likely <span className="font-mono tabular-nums">{formatRange(r.position_p10, r.position_p90)}</span>)
            </span>
          </p>
          <p className={`${T_CAPTION} font-mono tabular-nums`}>
            {r.race_time_change_s === null
              ? 'Race time change n/a'
              : `Race time ${formatTimeChange(r.race_time_change_s)} (likely ${formatTimeRange(r.race_time_change_p10, r.race_time_change_p90)})`}
          </p>
          {r.within_uncertainty && <p className="text-caption text-amber-300">Within model uncertainty.</p>}
          {notes.filter((w) => w.driver_number === r.driver_number).map(note)}
        </div>
      ))}
      {notes.filter((w) => !shownIds.has(w.driver_number)).map(note)}
    </div>
  );
}

interface ResultListProps {
  analysis: StrategyAnalysis;
  scenario: StrategySimulation | null;
  focused: number | null;
  onFocus: (driverNumber: number | null) => void;
}

export function ResultList({ analysis, scenario, focused, onFocus }: ResultListProps) {
  const size = analysis.drivers.length;
  const actual = actualClassification(analysis);
  const info = new Map(analysis.drivers.map((d) => [d.driver_number, d]));
  const rows: { id: number; row: StrategyResultRow | null; position: number | null; real: number | null; gap: string }[] = scenario
    ? scenario.result.map((r) => ({
        id: r.driver_number,
        row: r,
        position: r.new_position,
        real: r.real_position,
        gap: formatRaceGap(r.status, r.new_position, r.gap_to_winner_s, r.laps_down),
      }))
    : actual.map((a) => ({
        id: a.driver.driver_number,
        row: null,
        position: a.position,
        real: a.position,
        gap: formatRaceGap(a.driver.status, a.position, a.gap_s, a.laps_down),
      }));
  const list = useFlip(rows.map((r) => r.id).join());

  return (
    <>
      <div className={`${COLUMNS} border-b border-white/[0.07] pb-1 ${T_CAPTION} font-semibold uppercase`}>
        <span>{scenario ? 'Sim' : 'Pos'}</span>
        <span>Driver</span>
        <span>{scenario ? 'Real' : ''}</span>
        <span>{scenario ? '+/-' : ''}</span>
        <span className="text-center" title="10th to 90th percentile of the simulated positions">
          {scenario ? 'Likely range' : ''}
        </span>
        <span className="text-right">Gap</span>
      </div>
      <ul ref={list} className="relative min-h-0 lg:flex-1 lg:overflow-y-auto">
        {rows.map(({ id, row, position, real, gap }) => {
          const driver = info.get(id);
          const colour = driver?.team_colour ?? FALLBACK_COLOUR;
          const who = driver?.name_acronym ?? `${id}`;
          return (
            <li
              key={id}
              data-id={id}
              tabIndex={0}
              onMouseEnter={() => onFocus(id)}
              onMouseLeave={() => onFocus(null)}
              onFocus={() => onFocus(id)}
              onBlur={() => onFocus(null)}
              className={`${COLUMNS} h-7 border-b border-white/[0.05] font-mono text-body tabular-nums text-white ${FOCUS} focus-visible:ring-inset ${
                row?.edited ? 'bg-white/[0.08]' : focused === id ? 'bg-white/[0.04]' : ''
              }`}
            >
              <span className="font-semibold">{position === null ? unplacedLabel(driver?.status ?? 'not_classified') : `P${position}`}</span>
              <span className="flex min-w-0 items-center gap-1.5 font-sans">
                <span className="h-4 w-1 shrink-0 rounded-full" style={{ backgroundColor: colour }} />
                <span className="font-semibold">{who}</span>
                {row?.edited && (
                  <Pencil size={ICON.sm} className="hidden shrink-0 text-violet-200 sm:block" aria-label="strategy changed" />
                )}
              </span>
              <span className="text-zinc-400">{row ? formatPosition(real) : ''}</span>
              <span className="flex items-center gap-0.5">
                {row && <Change value={row.position_change} />}
                {row?.within_uncertainty && (
                  <span className="text-amber-300" title="Within model uncertainty" aria-label="within model uncertainty">
                    ~
                  </span>
                )}
              </span>
              {row ? <Range row={row} size={size} colour={colour} /> : <span />}
              <span className="text-right text-caption text-zinc-300">{gap}</span>
            </li>
          );
        })}
      </ul>
      {scenario && (
        <p className={T_CAPTION}>
          Sim is one nominal run. Bar: likely range. White tick: actual. ~ within model uncertainty.
        </p>
      )}
    </>
  );
}

/** Title of the result column, naming whether it shows facts or a scenario. */
export function ResultTitle({ hypothetical, chip }: { hypothetical: boolean; chip: string | null }) {
  return (
    <div className="flex items-center justify-between gap-2">
      <h2 className={T_TITLE}>{hypothetical ? 'Hypothetical order' : 'Actual result'}</h2>
      {chip && (
        <span role="status" className="rounded border border-amber-500/40 bg-amber-500/10 px-1.5 text-caption font-semibold text-amber-300">
          {chip}
        </span>
      )}
    </div>
  );
}
