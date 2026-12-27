import { useMemo, useState } from 'react';
import { StrategyAnalysis, StrategyLap, StrategySimulation } from '../../types/f1';
import { BLOCK, T_CAPTION, T_TITLE } from '../detailStyles';
import { FALLBACK_COLOUR, FOCUS, useSize } from './shared';

const PAD = { left: 34, right: 40, top: 8, bottom: 20 };

type View = 'position' | 'gap';

interface Series {
  number: number;
  who: string;
  colour: string;
  /** Second highlighted car of a team: lighter, with markers */
  second: boolean;
  highlight: boolean;
  actual: StrategyLap[];
  sim: StrategyLap[] | null;
}

/** Mixes a hex colour towards white to tell team mates apart. */
function lighten(hex: string): string {
  const n = parseInt(hex.slice(1), 16);
  const mix = (v: number) => Math.round(v + (255 - v) * 0.55);
  return `rgb(${mix((n >> 16) & 255)},${mix((n >> 8) & 255)},${mix(n & 255)})`;
}

interface LapChartProps {
  analysis: StrategyAnalysis;
  scenario: StrategySimulation | null;
  /** Drivers open in the editor */
  open: number[];
  focused: number | null;
  /** Set when the scenario no longer matches the editor */
  outdated: boolean;
}

export function LapChart({ analysis, scenario, open, focused, outdated }: LapChartProps) {
  const [view, setView] = useState<View>('position');
  const [lap, setLap] = useState<number | null>(null);
  const [ref, { width, height }] = useSize<HTMLDivElement>();

  const series = useMemo(() => {
    const sim = new Map(scenario?.drivers.map((d) => [d.driver_number, d]));
    const teams = new Set<string>();
    const out: Series[] = analysis.drivers.map((d) => {
      const hypothetical = sim.get(d.driver_number);
      const highlight = hypothetical?.edited || open.includes(d.driver_number) || focused === d.driver_number;
      const team = d.team_colour ?? FALLBACK_COLOUR;
      const second = highlight && teams.has(team);
      if (highlight) teams.add(team);
      return {
        number: d.driver_number,
        who: d.name_acronym ?? `${d.driver_number}`,
        colour: second ? lighten(team) : team,
        second,
        highlight,
        actual: d.laps,
        sim: hypothetical?.laps ?? null,
      };
    });
    // Highlighted lines are drawn last, on top
    return out.sort((a, b) => Number(a.highlight) - Number(b.highlight));
  }, [analysis, scenario, open, focused]);

  const laps = analysis.race_laps;
  const size = analysis.drivers.length;
  const marked = series.filter((s) => s.highlight);
  const penalised = analysis.drivers.some((d) => Math.abs(d.time_correction_s ?? 0) >= 1);

  const gapMax = useMemo(() => {
    const pool = marked.length ? marked : series;
    const values = pool.flatMap((s) => [...s.actual, ...(s.sim ?? [])].map((l) => l.gap_to_leader_s ?? 0));
    return Math.ceil(Math.max(10, ...values) / 10) * 10;
  }, [series, marked]);

  const w = Math.max(width - PAD.left - PAD.right, 1);
  const h = Math.max(height - PAD.top - PAD.bottom, 1);
  const x = (l: number) => PAD.left + ((l - 1) / Math.max(laps - 1, 1)) * w;
  const value = (l: StrategyLap) => (view === 'position' ? l.position : l.gap_to_leader_s);
  const yOf = (v: number) => PAD.top + (view === 'position' ? (v - 1) / Math.max(size - 1, 1) : Math.min(v / gapMax, 1.05)) * h;

  /** Breaks the line where a value is missing. */
  const path = (points: StrategyLap[]) => {
    let pen = 'M';
    return points
      .map((p) => {
        const v = value(p);
        if (v === null) {
          pen = 'M';
          return '';
        }
        const d = `${pen}${x(p.lap).toFixed(1)} ${yOf(v).toFixed(1)}`;
        pen = 'L';
        return d;
      })
      .join('');
  };

  const yTicks =
    view === 'position'
      ? [1, 5, 10, 15, 20].filter((p) => p <= size)
      : [0, 0.25, 0.5, 0.75, 1].map((f) => Math.round(f * gapMax));
  // Every 10th lap, every 20th when narrow, so the labels never collide
  const step = w < 400 ? 20 : 10;
  const xTicks = [1, ...Array.from({ length: Math.floor((laps - 5) / step) }, (_, i) => (i + 1) * step), laps];

  // Acronyms at the line ends, highlighted first, never overlapping
  const ends: { s: Series; y: number }[] = [];
  const lastPoint = (s: Series) => [...(s.sim ?? s.actual)].reverse().find((p) => value(p) !== null);
  const byEnd = [...series].sort(
    (a, b) => Number(b.highlight) - Number(a.highlight) || (lastPoint(a)?.position ?? 99) - (lastPoint(b)?.position ?? 99),
  );
  for (const s of byEnd) {
    const last = lastPoint(s);
    // Cars that stopped early or left the gap scale get no label at the edge
    if (!last || last.lap < laps - 3) continue;
    const y = yOf(value(last)!);
    if (y > PAD.top + h + 1) continue;
    if (ends.every((e) => Math.abs(e.y - y) >= 11)) ends.push({ s, y });
  }

  const move = (e: React.PointerEvent) => {
    const box = e.currentTarget.getBoundingClientRect();
    const f = (e.clientX - box.left - PAD.left) / w;
    setLap(Math.min(laps, Math.max(1, Math.round(f * (laps - 1)) + 1)));
  };

  const format = (l: StrategyLap | undefined) =>
    !l || l.position === null
      ? '—'
      : `P${l.position}${l.gap_to_leader_s === null ? '' : ` +${l.gap_to_leader_s.toFixed(1)}s`}`;
  const readout =
    lap === null
      ? []
      : [...marked]
          .map((s) => ({ s, sim: s.sim?.find((p) => p.lap === lap), actual: s.actual.find((p) => p.lap === lap) }))
          .sort((a, b) => ((a.sim ?? a.actual)?.position ?? 99) - ((b.sim ?? b.actual)?.position ?? 99))
          .slice(0, 6);

  return (
    <>
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
        <h2 className={T_TITLE}>{view === 'position' ? 'Lap chart' : 'Gap to leader'}</h2>
        {outdated && <span className="rounded border border-amber-500/40 bg-amber-500/10 px-1.5 text-caption font-semibold text-amber-300">Outdated</span>}
        <span className={`${T_CAPTION} flex items-center gap-3`}>
          <span className="flex items-center gap-1">
            <svg width="20" height="4" aria-hidden>
              <line x1="0" x2="20" y1="2" y2="2" stroke="white" strokeWidth="2" strokeDasharray="4 3" />
            </svg>
            actual
          </span>
          {scenario && (
            <span className="flex items-center gap-1">
              <svg width="20" height="4" aria-hidden>
                <line x1="0" x2="20" y1="2" y2="2" stroke="white" strokeWidth="2" />
              </svg>
              hypothetical
            </span>
          )}
        </span>
        <div className="glass-control ml-auto flex rounded-lg p-0.5 text-caption font-semibold" role="group" aria-label="Chart view">
          {(['position', 'gap'] as const).map((v) => (
            <button
              key={v}
              type="button"
              aria-pressed={view === v}
              onClick={() => setView(v)}
              className={`rounded px-2 py-1.5 lg:py-0.5 ${FOCUS} ${view === v ? 'bg-white/[0.14] text-white' : 'text-zinc-400 hover:text-white'}`}
            >
              {v === 'position' ? 'Positions' : 'Gap'}
            </button>
          ))}
        </div>
      </div>
      <div ref={ref} className="relative h-72 min-h-0 lg:h-auto lg:flex-1">
        {width > 0 && height > 0 && (
          <svg
            width={width}
            height={height}
            className={`absolute inset-0 touch-pan-y rounded ${FOCUS} ${outdated ? 'opacity-50' : ''}`}
            role="img"
            tabIndex={0}
            aria-label={`${view === 'position' ? 'Position' : 'Gap to the leader'} per lap. Left and right arrow keys read single laps.`}
            onPointerMove={move}
            onPointerDown={move}
            onPointerLeave={() => setLap(null)}
            onBlur={() => setLap(null)}
            onKeyDown={(e) => {
              if (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight') return;
              e.preventDefault();
              setLap((l) => Math.min(laps, Math.max(1, (l ?? 1) + (e.key === 'ArrowRight' ? 1 : -1))));
            }}
          >
            <defs>
              <clipPath id="strategy-plot">
                <rect x={PAD.left - 3} y={PAD.top - 4} width={w + 6} height={h + 8} />
              </clipPath>
            </defs>
            {analysis.neutralisations.map((n, i) => {
              if (n.lap_start === null) return null;
              const from = x(Math.max(1, n.lap_start - 0.5));
              const to = x(Math.min(laps, (n.until_finish ? laps : (n.lap_end ?? n.lap_start)) + 0.5));
              return (
                <g key={i}>
                  <rect x={from} y={PAD.top} width={to - from} height={h} fill="rgba(251,191,36,0.1)" />
                  <text x={Math.min(PAD.left + w - 12, Math.max(PAD.left + 12, (from + to) / 2))} y={PAD.top + h - 4} textAnchor="middle" className="fill-amber-300 text-caption font-semibold">
                    {n.type}
                  </text>
                </g>
              );
            })}
            {yTicks.map((t) => (
              <g key={t}>
                <line x1={PAD.left} x2={PAD.left + w} y1={yOf(t)} y2={yOf(t)} stroke="rgba(255,255,255,0.07)" />
                <text x={PAD.left - 6} y={yOf(t) + 4} textAnchor="end" className="fill-zinc-400 font-mono text-caption">
                  {view === 'position' ? `P${t}` : `${t}s`}
                </text>
              </g>
            ))}
            {xTicks.map((t) => (
              <text key={t} x={x(t)} y={height - 5} textAnchor={t === 1 ? 'start' : t === laps ? 'end' : 'middle'} className="fill-zinc-400 font-mono text-caption">
                {t === 1 && w >= 400 ? 'Lap 1' : t}
              </text>
            ))}
            <g clipPath="url(#strategy-plot)" fill="none" strokeLinejoin="round">
              {series.map((s) => (
                <g key={s.number} stroke={s.highlight ? s.colour : '#71717A'} opacity={s.highlight ? 1 : marked.length ? 0.28 : 0.6}>
                  {/* Actual race: dashed. Without a scenario it is the only line. */}
                  {(s.highlight || !s.sim) && (
                    <path d={path(s.actual)} strokeWidth={s.highlight ? 1.75 : 1} strokeDasharray="4 4" opacity={s.sim ? 0.8 : 1} />
                  )}
                  {s.sim && <path d={path(s.sim)} strokeWidth={s.highlight ? 2.5 : 1} />}
                  {s.second &&
                    (s.sim ?? s.actual)
                      .filter((p) => p.lap % 6 === 0 && value(p) !== null)
                      .map((p) => <circle key={p.lap} cx={x(p.lap)} cy={yOf(value(p)!)} r={2.5} fill={s.colour} />)}
                </g>
              ))}
            </g>
            {ends.map(({ s, y }) => (
              <text
                key={s.number}
                x={PAD.left + w + 5}
                y={y + 4}
                className={`text-caption ${s.highlight ? 'font-semibold' : ''}`}
                fill={s.highlight ? s.colour : '#9CA3AF'}
              >
                {s.who}
              </text>
            ))}
            {lap !== null && (
              <g pointerEvents="none">
                <line x1={x(lap)} x2={x(lap)} y1={PAD.top} y2={PAD.top + h} stroke="rgba(255,255,255,0.6)" />
                {marked.map((s) => {
                  const p = (s.sim ?? s.actual).find((q) => q.lap === lap);
                  const v = p ? value(p) : null;
                  return v === null || yOf(v) > PAD.top + h + 1 ? null : <circle key={s.number} cx={x(lap)} cy={yOf(v)} r={3.5} fill={s.colour} />;
                })}
              </g>
            )}
          </svg>
        )}
        {lap !== null && (
          <div
            aria-live="polite"
            className={`${BLOCK} pointer-events-none absolute top-2 !bg-black/90 px-2 py-1.5 font-mono text-caption tabular-nums text-white ${
              x(lap) > width / 2 ? 'left-10' : 'right-11'
            }`}
          >
            <p className="font-semibold">Lap {lap}</p>
            {readout.length === 0 && <p className="text-zinc-400">Pick or hover a driver</p>}
            {readout.map(({ s, sim, actual }) => (
              <p key={s.number} className="flex gap-2 whitespace-nowrap">
                <span className="w-8 font-semibold" style={{ color: s.colour }}>
                  {s.who}
                </span>
                {s.sim && <span>sim {format(sim)}</span>}
                <span className="text-zinc-400">actual {format(actual)}</span>
              </p>
            ))}
          </div>
        )}
      </div>
      {view === 'gap' ? (
        <p className={T_CAPTION}>Each line is measured to the leader of its own run. Scale fits the highlighted drivers.</p>
      ) : (
        penalised && <p className={T_CAPTION}>Lines show order on the road. Time penalties count only in the result.</p>
      )}
    </>
  );
}
