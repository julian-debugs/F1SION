import React, { memo, useId, useMemo } from 'react';
import { Trace, TraceSample, deltaAt } from '../utils/telemetry';
import { T_TITLE, T_CAPTION } from './detailStyles';

export interface LapSeries {
  label: string;
  color: string;
  /** Dashes the second driver so team mates stay distinguishable */
  dash?: string;
  trace: Trace;
}

const W = 1000;

interface Channel {
  title: string;
  height: number;
  min: number;
  max: number;
  /** Point list for one lap, in data units */
  points: (trace: Trace) => [number, number | null][];
}

/** Holds each value until the next sample (on/off and integer channels). */
const steps = (samples: TraceSample[], value: (p: TraceSample) => number | null) =>
  samples.flatMap((p, i): [number, number | null][] => [
    [p.s, value(p)],
    [samples[i + 1]?.s ?? p.s, value(p)],
  ]);

/** SVG path with gaps where a value is missing. */
function toPath(points: [number, number | null][], channel: Channel): string {
  let pen = 'M';
  return points
    .map(([s, v]) => {
      if (v === null) {
        pen = 'M';
        return '';
      }
      const y = channel.height - ((v - channel.min) / (channel.max - channel.min)) * channel.height;
      const cmd = `${pen}${(s * W).toFixed(1)} ${y.toFixed(1)}`;
      pen = 'L';
      return cmd;
    })
    .join('');
}

interface TelemetryChartsProps {
  a: LapSeries;
  b: LapSeries;
  /** Lap fraction where sector 1 and 2 end */
  sectorMarks: number[];
  cursor: number | null;
  /** Lap fraction each car has covered during a replay; null shows the full laps */
  reveal: { a: number; b: number } | null;
  onCursor: (s: number | null) => void;
}

export const TelemetryCharts: React.FC<TelemetryChartsProps> = memo(function TelemetryCharts({
  a,
  b,
  sectorMarks,
  cursor,
  reveal,
  onCursor,
}) {
  const id = useId();
  // The delta only exists where both cars have been
  const shown = {
    a: reveal?.a ?? 1,
    b: reveal?.b ?? 1,
    delta: reveal ? Math.min(reveal.a, reveal.b) : 1,
  };
  const clip = (chartHeight: number, key: keyof typeof shown) => `url(#${id}${chartHeight}${key})`;
  // Memoised: a replay re-renders every frame, the curve only changes with the laps
  const deltas = useMemo(
    () => Array.from({ length: 401 }, (_, i): [number, number] => [i / 400, deltaAt(a.trace, b.trace, i / 400)]),
    [a, b],
  );
  const span = Math.max(0.1, ...deltas.map(([, v]) => Math.abs(v)));
  const topSpeed = Math.max(...[a, b].flatMap((l) => l.trace.samples.map((p) => p.speed)));

  const lowSpeed = Math.min(...[a, b].flatMap((l) => l.trace.samples.map((p) => p.speed)));

  const channels: Channel[] = [
    { title: 'Speed (km/h)', height: 160, min: Math.max(0, lowSpeed - 10), max: topSpeed + 10, points: (t) => t.samples.map((p) => [p.s, p.speed]) },
    { title: 'Throttle (%)', height: 80, min: -4, max: 104, points: (t) => t.samples.map((p) => [p.s, p.throttle ?? null]) },
    { title: 'Brake (on / off)', height: 36, min: -0.1, max: 1.1, points: (t) => steps(t.samples, (p) => (p.brake == null ? null : Number(p.brake))) },
    { title: 'Gear', height: 70, min: 0.5, max: 8.5, points: (t) => steps(t.samples, (p) => p.gear ?? null) },
  ];

  const move = (e: React.PointerEvent<SVGSVGElement>) => {
    const box = e.currentTarget.getBoundingClientRect();
    onCursor(Math.min(1, Math.max(0, (e.clientX - box.left) / box.width)));
  };

  const chart = (title: string, height: number, children: React.ReactNode, aside?: string) => (
    <div key={title}>
      <div className="flex justify-between gap-2">
        <span className={T_TITLE}>{title}</span>
        {aside && <span className={T_CAPTION}>{aside}</span>}
      </div>
      <svg
        role="img"
        aria-label={`${title} over lap distance, ${a.label} against ${b.label}`}
        viewBox={`0 0 ${W} ${height}`}
        preserveAspectRatio="none"
        className="block w-full touch-none cursor-crosshair"
        style={{ height }}
        onPointerMove={move}
        onPointerDown={move}
        onPointerLeave={() => onCursor(null)}
      >
        <defs>
          {(Object.keys(shown) as (keyof typeof shown)[]).map((key) => (
            <clipPath key={key} id={`${id}${height}${key}`}>
              <rect x={0} y={-10} width={shown[key] * W} height={height + 20} />
            </clipPath>
          ))}
        </defs>
        {sectorMarks.map((s) => (
          <line key={s} x1={s * W} x2={s * W} y1={0} y2={height} stroke="rgba(255,255,255,0.18)" strokeDasharray="3 4" vectorEffect="non-scaling-stroke" />
        ))}
        <line x1={0} x2={W} y1={height} y2={height} stroke="rgba(255,255,255,0.07)" vectorEffect="non-scaling-stroke" />
        {children}
        {reveal && (
          <line x1={Math.max(reveal.a, reveal.b) * W} x2={Math.max(reveal.a, reveal.b) * W} y1={0} y2={height} stroke="white" strokeOpacity={0.35} vectorEffect="non-scaling-stroke" />
        )}
        {cursor !== null && (
          <line x1={cursor * W} x2={cursor * W} y1={0} y2={height} stroke="white" strokeOpacity={0.6} vectorEffect="non-scaling-stroke" />
        )}
      </svg>
    </div>
  );

  const line = (d: string, series: LapSeries, chartHeight: number, key: keyof typeof shown) => (
    <path key={series.label} clipPath={clip(chartHeight, key)} d={d} fill="none" stroke={series.color} strokeWidth={1.75} strokeDasharray={series.dash} vectorEffect="non-scaling-stroke" />
  );

  const deltaChannel: Channel = { title: 'Delta', height: 100, min: -span, max: span, points: () => deltas };

  return (
    <div className="space-y-3">
      {chart(
        `Delta (s): ${b.label} vs ${a.label}`,
        deltaChannel.height,
        <>
          <line x1={0} x2={W} y1={50} y2={50} stroke="rgba(255,255,255,0.3)" vectorEffect="non-scaling-stroke" />
          {line(toPath(deltas, deltaChannel), { ...b, dash: undefined }, deltaChannel.height, 'delta')}
        </>,
        `above zero: ${b.label} behind · scale ±${span.toFixed(2)} s`,
      )}
      {channels.map((c) => chart(c.title, c.height, (['a', 'b'] as const).map((key) => {
        const lap = key === 'a' ? a : b;
        return line(toPath(c.points(lap.trace), c), lap, c.height, key);
      })))}
      <div className={`flex justify-between ${T_CAPTION}`}>
        <span>Start</span>
        <span>Lap distance (dashed: sector boundaries)</span>
        <span>Finish</span>
      </div>
    </div>
  );
});
