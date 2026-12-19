import React, { useEffect, useMemo, useState } from 'react';
import { AlertTriangle, FastForward, Pause, Play, RotateCcw } from 'lucide-react';
import { Driver, LapTelemetry, Session, TrackLayout } from '../types/f1';
import { fetchDrivers, fetchLapTelemetry, fetchTrackLayout } from '../services/api';
import { buildTrace, deltaAt, interpolate, miniSectors, sampleAt } from '../utils/telemetry';
import { computeViewport } from '../utils/viewport';
import { formatTimeMMSS } from '../utils/driver';
import { SessionPicker } from './SessionPicker';
import { LapSeries, TelemetryCharts } from './TelemetryCharts';
import { Panel } from './ui/Panel';
import { InfoBubble } from './ui/InfoBubble';
import { usePlayback } from '../utils/usePlayback';
import { ERROR_BOX, ICON, T_BODY, T_CAPTION, T_TITLE, T_VALUE, WARN_BADGE } from './detailStyles';

const MINI_SECTORS = 25;
const FALLBACK_COLOUR = '#e4e4e7';

/** True when two #RRGGBB colours are too close to tell apart (team mates). */
const similar = (x: string, y: string) =>
  [1, 3, 5].reduce((sum, i) => sum + Math.abs(parseInt(x.slice(i, i + 2), 16) - parseInt(y.slice(i, i + 2), 16)), 0) < 90;

interface ComparePanelProps {
  sessions: Session[];
  selectedSession: Session | null;
  onSelectSession: (session: Session) => void;
}

interface Laps {
  a: LapTelemetry;
  b: LapTelemetry;
}

/** Track outline coloured by the faster driver per mini sector, with a cursor dot. */
const DeltaMap: React.FC<{ layout: TrackLayout; a: LapSeries; b: LapSeries; cursor: number | null; cars: { a: number; b: number } | null }> = ({ layout, a, b, cursor, cars }) => {
  const { points, fractions } = useMemo(() => {
    const view = computeViewport(layout.bounds);
    const points = layout.points.map((p) => ({
      x: view.offsetX + ((p.raw_x - layout.bounds.min_x) / view.safeWidth) * view.drawWidth,
      y: view.offsetY + ((layout.bounds.max_y - p.raw_y) / view.safeHeight) * view.drawHeight,
    }));
    const length = [0];
    for (let i = 1; i < points.length; i++) {
      length.push(length[i - 1] + Math.hypot(points[i].x - points[i - 1].x, points[i].y - points[i - 1].y));
    }
    return { points, fractions: length.map((l) => l / length[length.length - 1]) };
  }, [layout]);

  const gains = miniSectors(a.trace, b.trace, MINI_SECTORS);
  const at = (s: number) => ({
    x: interpolate(fractions, points.map((p) => p.x), s),
    y: interpolate(fractions, points.map((p) => p.y), s),
  });

  // Crop to the track plus room for the car and start labels
  const xs = points.map((p) => p.x);
  const ys = points.map((p) => p.y);
  const box = { left: Math.min(...xs) - 100, right: Math.max(...xs) + 100, top: Math.min(...ys) - 60, bottom: Math.max(...ys) + 60 };

  return (
    <svg viewBox={`${box.left} ${box.top} ${box.right - box.left} ${box.bottom - box.top}`} className="w-full max-h-80 lg:max-h-none lg:absolute lg:inset-0 lg:h-full" role="img" aria-label={`Track map coloured by the faster driver: ${a.label} or ${b.label}`}>
      {gains.map((gain, i) => {
        const from = i / MINI_SECTORS;
        const to = (i + 1) / MINI_SECTORS;
        const path = [at(from), ...points.filter((_, j) => fractions[j] > from && fractions[j] < to), at(to)];
        return (
          <polyline
            key={i}
            points={path.map((p) => `${p.x},${p.y}`).join(' ')}
            fill="none"
            stroke={gain > 0 ? a.color : b.color}
            strokeWidth={16}
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        );
      })}
      <circle cx={points[0].x} cy={points[0].y} r={9} fill="white" stroke="#e10600" strokeWidth={4} />
      {cars &&
        ([[a, cars.a, -34], [b, cars.b, 34]] as const).map(([lap, s, offset]) => (
          <g key={lap.label} transform={`translate(${at(s).x}, ${at(s).y})`}>
            {/* B is drawn smaller so both stay visible side by side */}
            <circle r={offset < 0 ? 18 : 11} fill={lap.color} stroke="white" strokeWidth={4} />
            <g transform={`translate(${at(s).x > box.right - 110 ? -58 : 58}, ${offset})`}>
              <rect x={-36} y={-17} width={72} height={34} rx={17} fill="rgba(7,8,11,0.9)" stroke={lap.color} strokeWidth={3} strokeDasharray={lap.dash} />
              <text y={7} textAnchor="middle" fill="white" fontSize={21} fontWeight={600}>{lap.label}</text>
            </g>
          </g>
        ))}
      {cursor !== null && <circle cx={at(cursor).x} cy={at(cursor).y} r={16} fill="white" stroke="#07080b" strokeWidth={6} />}
    </svg>
  );
};

export const ComparePanel: React.FC<ComparePanelProps> = ({ sessions, selectedSession, onSelectSession }) => {
  const sessionKey = selectedSession?.session_key;
  const [roster, setRoster] = useState<{ key: number; drivers: Driver[]; layout: TrackLayout | null } | null>(null);
  const [pick, setPick] = useState<[number, number] | null>(null);
  const [laps, setLaps] = useState<Laps | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [cursor, setCursor] = useState<number | null>(null);

  // Drivers and track for the session; default to P1 against P2
  useEffect(() => {
    if (!sessionKey) return;
    let cancelled = false;
    setRoster(null);
    setPick(null);
    setLaps(null);
    setError(null);
    Promise.all([fetchDrivers(sessionKey), fetchTrackLayout(sessionKey).catch(() => null)])
      .then(([drivers, layout]) => {
        if (cancelled) return;
        const timed = drivers.filter((d) => !d.no_classification);
        setRoster({ key: sessionKey, drivers: timed, layout });
        if (timed.length >= 2) setPick([timed[0].driver_number, timed[1].driver_number]);
        else setError('Fewer than two drivers set a time in this session.');
      })
      .catch((e: Error) => !cancelled && setError(e.message));
    return () => {
      cancelled = true;
    };
  }, [sessionKey]);

  useEffect(() => {
    // The pick can be one render behind after a session change
    if (!pick || roster?.key !== sessionKey || !sessionKey) return;
    let cancelled = false;
    setLaps(null);
    setError(null);
    Promise.all([fetchLapTelemetry(sessionKey, pick[0]), fetchLapTelemetry(sessionKey, pick[1])])
      .then(([a, b]) => !cancelled && setLaps({ a, b }))
      .catch((e: Error) => !cancelled && setError(e.message));
    return () => {
      cancelled = true;
    };
  }, [pick, roster, sessionKey]);

  const series = useMemo((): [LapSeries, LapSeries] | null => {
    if (!laps || !roster) return null;
    const find = (n: number) => roster.drivers.find((d) => d.driver_number === n);
    const da = find(laps.a.driver_number);
    const db = find(laps.b.driver_number);
    if (!da || !db) return null;
    const colourB = similar(da.team_colour, db.team_colour) ? FALLBACK_COLOUR : db.team_colour;
    return [
      { label: da.name_acronym, color: da.team_colour, trace: buildTrace(laps.a) },
      { label: db.name_acronym, color: colourB, dash: '6 4', trace: buildTrace(laps.b) },
    ];
  }, [laps, roster]);

  const { time, playing, speed, setSpeed, toggle, stop } = usePlayback(
    laps ? Math.max(laps.a.lap_duration, laps.b.lap_duration) : 0,
  );
  useEffect(stop, [laps, stop]);
  const cars = useMemo(
    () =>
      series && time !== null
        ? { a: interpolate(series[0].trace.t, series[0].trace.s, time), b: interpolate(series[1].trace.t, series[1].trace.s, time) }
        : null,
    [series, time],
  );
  // Hovering is ignored while the replay runs
  const hover = playing ? null : cursor;

  // Sector ends of driver A's lap, taken from the reference layout durations
  const sectorMarks = useMemo(() => {
    const sectors = roster?.layout?.sectors;
    const total = roster?.layout?.lap_duration;
    if (!series || !sectors || !total) return [];
    const [a] = series;
    return [sectors.sector_1, sectors.sector_1 + sectors.sector_2].map((t) =>
      interpolate(a.trace.t, a.trace.s, (t / total) * a.trace.lapDuration),
    );
  }, [roster, series]);

  const select = (slot: 0 | 1) => (
    <select
      aria-label={slot === 0 ? 'First driver' : 'Second driver'}
      className="glass-control rounded-lg px-2.5 py-1 text-body font-semibold text-white cursor-pointer focus:outline-none focus-visible:ring-2 focus-visible:ring-white/40"
      value={pick?.[slot] ?? ''}
      disabled={!pick}
      onChange={(e) => {
        if (!pick) return;
        const next: [number, number] = [pick[0], pick[1]];
        // Picking the other side's driver swaps the two
        if (next[1 - slot] === Number(e.target.value)) next[1 - slot] = next[slot];
        next[slot] = Number(e.target.value);
        setPick(next);
      }}
    >
      {roster?.drivers.map((d) => (
        <option key={d.driver_number} value={d.driver_number} className="bg-zinc-950 text-white">
          {d.position != null ? `P${d.position} ` : ''}
          {d.name_acronym} · {d.team_name}
        </option>
      ))}
    </select>
  );

  const lapSummary = (lap: LapTelemetry, s: LapSeries) => {
    const differs = lap.classified_best != null && Math.abs(lap.classified_best - lap.lap_duration) > 0.0005;
    const position = hover ?? (cars ? (s.label === series?.[0].label ? cars.a : cars.b) : null);
    const here = position !== null ? sampleAt(s.trace, position) : null;
    return (
      <div className="space-y-1">
        <div className="flex items-center gap-2">
          <svg width="22" height="6" aria-hidden>
            <line x1="0" x2="22" y1="3" y2="3" stroke={s.color} strokeWidth="3" strokeDasharray={s.dash} />
          </svg>
          <span className="text-heading font-semibold">{s.label}</span>
          <span className={T_VALUE}>{formatTimeMMSS(lap.lap_duration)}</span>
          {lap.lap_number != null && <span className={T_CAPTION}>lap {lap.lap_number}</span>}
        </div>
        {differs && (
          <div className={`${WARN_BADGE} px-2 py-0.5 text-caption`}>
            Official best is {formatTimeMMSS(lap.classified_best!)}: this lap may have been deleted.
          </div>
        )}
        <div className={`${T_CAPTION} font-mono tabular-nums h-4 truncate`}>
          {here
            ? `${Math.round(here.speed)} km/h · gear ${here.gear ?? '—'} · throttle ${here.throttle ?? '—'}% · brake ${here.brake == null ? '—' : here.brake ? 'on' : 'off'}`
            : '— km/h · gear — · throttle —% · brake —'}
        </div>
      </div>
    );
  };

  /** Gap at the hovered point, or where the trailing car is during a replay */
  const gapText = ([a, b]: [LapSeries, LapSeries]) => {
    const s = hover ?? (cars ? Math.min(cars.a, cars.b) : null);
    if (s === null) return 'Hover the charts or press play';
    const delta = deltaAt(a.trace, b.trace, s);
    return `${b.label} ${Math.abs(delta).toFixed(2)} s ${delta > 0 ? 'behind' : 'ahead'} · ${Math.round(s * a.trace.length)} m`;
  };

  return (
    <>
      <Panel className="flex flex-wrap items-center gap-2 px-3 py-2">
        {select(0)}
        <span className={T_CAPTION}>vs</span>
        {select(1)}
        <span className={T_CAPTION}>Fastest qualifying lap of each driver</span>
        <InfoBubble label="About this data">
          Actual car data at about 4 samples per second. Distance is computed from speed, so it is approximate, and
          the delta between start and finish can be off by about 0.1 s. The value at the finish matches the lap times.
          Both cars are drawn on one reference line (the fastest lap of the session) at their computed distance.
        </InfoBubble>
        <SessionPicker sessions={sessions} selectedSession={selectedSession} onSelectSession={onSelectSession} />
      </Panel>

      {error && (
        <div role="alert" className={`${ERROR_BOX} px-4 py-2 text-body flex items-center gap-2`}>
          <AlertTriangle size={ICON.md} className="shrink-0" />
          {error}
        </div>
      )}

      {!series || !laps ? (
        !error && <p className={T_BODY}>{selectedSession ? 'Loading telemetry…' : 'No qualifying session available.'}</p>
      ) : (
        <div className="flex-1 min-h-0 overflow-y-auto lg:overflow-hidden grid grid-cols-1 lg:grid-cols-12 gap-3 content-start lg:content-stretch">
          <Panel className="lg:col-span-5 flex flex-col p-4 gap-3 lg:overflow-y-auto">
            {lapSummary(laps.a, series[0])}
            {lapSummary(laps.b, series[1])}
            <div className={`${T_VALUE} h-5 truncate`}>{gapText(series)}</div>
            {roster?.layout && (
              <>
                <h3 className={T_TITLE}>Who is faster where</h3>
                <div className="relative lg:flex-1 lg:min-h-64">
                  <DeltaMap layout={roster.layout} a={series[0]} b={series[1]} cursor={hover} cars={cars} />
                </div>
              </>
            )}
            {/* Same controls as the Qualifying tab */}
            <div className="mt-auto flex flex-wrap items-center justify-center gap-2 pt-1">
              <button
                type="button"
                onClick={toggle}
                className="flex items-center gap-2 px-3 py-1.5 rounded-lg bg-f1-red hover:bg-f1-red-hover text-white font-semibold text-body transition-colors focus:outline-none focus-visible:ring-2 focus-visible:ring-white/40"
              >
                {playing ? <Pause size={ICON.md} /> : <Play size={ICON.md} />}
                <span>{playing ? 'Pause' : 'Play'}</span>
              </button>
              <button
                type="button"
                onClick={stop}
                disabled={time === null}
                className="glass-control p-1.5 rounded-lg text-zinc-300 hover:text-white disabled:opacity-40 transition-colors focus:outline-none focus-visible:ring-2 focus-visible:ring-white/40"
                title="Reset and show full laps"
                aria-label="Reset replay and show full laps"
              >
                <RotateCcw size={ICON.md} />
              </button>
              <div className="flex items-center gap-1 glass-control p-1 rounded-lg ml-2">
                <FastForward size={ICON.sm} className="text-zinc-400 mx-1" />
                {[0.5, 1, 2, 4].map((v) => (
                  <button
                    key={v}
                    type="button"
                    onClick={() => setSpeed(v)}
                    aria-pressed={speed === v}
                    className={`px-2 py-0.5 rounded text-caption font-semibold transition-colors ${speed === v ? 'bg-white/[0.08] text-white' : 'text-zinc-400 hover:text-zinc-200'}`}
                  >
                    {v}x
                  </button>
                ))}
              </div>
              <div className="basis-full text-center text-body text-zinc-400">
                Time: <span className="font-mono tabular-nums text-white font-semibold">{formatTimeMMSS(time ?? 0)}</span>{' '}
                <span className="font-mono tabular-nums">/ {formatTimeMMSS(Math.max(laps.a.lap_duration, laps.b.lap_duration))}</span>
              </div>
            </div>
          </Panel>
          <Panel className="lg:col-span-7 p-4 lg:overflow-y-auto">
            <TelemetryCharts a={series[0]} b={series[1]} sectorMarks={sectorMarks} cursor={hover} reveal={cars} onCursor={setCursor} />
          </Panel>
        </div>
      )}
    </>
  );
};
