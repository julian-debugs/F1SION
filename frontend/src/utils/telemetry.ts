/**
 * Aligns two laps by distance. Distance is the integral of recorded speed,
 * normalised to each lap's own length, so both traces run over 0..1.
 */
import { LapTelemetry, TelemetrySample } from '../types/f1';

export interface TraceSample extends TelemetrySample {
  /** Fraction of the lap distance, 0..1 */
  s: number;
}

export interface Trace {
  samples: TraceSample[];
  /** Integrated lap length in metres (approximate) */
  length: number;
  lapDuration: number;
  /** Distance fraction and time anchors, from (0, 0) to (1, lapDuration) */
  s: number[];
  t: number[];
}

/** Linear interpolation over ascending xs, clamped at both ends. */
export function interpolate(xs: number[], ys: number[], x: number): number {
  if (x <= xs[0]) return ys[0];
  if (x >= xs[xs.length - 1]) return ys[ys.length - 1];
  let lo = 0;
  let hi = xs.length - 1;
  while (lo < hi - 1) {
    const mid = (lo + hi) >>> 1;
    if (xs[mid] <= x) lo = mid;
    else hi = mid;
  }
  const span = xs[hi] - xs[lo];
  return span > 0 ? ys[lo] + ((ys[hi] - ys[lo]) * (x - xs[lo])) / span : ys[lo];
}

export function buildTrace(lap: LapTelemetry): Trace {
  const { samples, lap_duration: duration } = lap;
  const first = samples[0];
  const last = samples[samples.length - 1];
  // Hold the first/last speed up to the timing line
  const t = [0, ...samples.map((p) => p.t), duration];
  const v = [first.speed, ...samples.map((p) => p.speed), last.speed].map((kmh) => kmh / 3.6);

  const d = [0];
  for (let i = 1; i < t.length; i++) {
    d.push(d[i - 1] + ((v[i] + v[i - 1]) / 2) * (t[i] - t[i - 1]));
  }
  const length = d[d.length - 1];
  const s = d.map((x) => x / length);

  return {
    samples: samples.map((p, i) => ({ ...p, s: s[i + 1] })),
    length,
    lapDuration: duration,
    s,
    t,
  };
}

/** Time of B minus time of A at the same lap fraction; positive = B behind. */
export function deltaAt(a: Trace, b: Trace, s: number): number {
  return interpolate(b.s, b.t, s) - interpolate(a.s, a.t, s);
}

/** Time B lost (+) or gained (-) against A within each of `count` equal segments. */
export function miniSectors(a: Trace, b: Trace, count: number): number[] {
  return Array.from(
    { length: count },
    (_, i) => deltaAt(a, b, (i + 1) / count) - deltaAt(a, b, i / count),
  );
}

/** The sample recorded closest to lap fraction `s`. */
export function sampleAt(trace: Trace, s: number): TraceSample {
  return trace.samples.reduce((best, p) => (Math.abs(p.s - s) < Math.abs(best.s - s) ? p : best));
}
