import { describe, expect, it } from 'vitest';
import { buildTrace, deltaAt, interpolate, miniSectors } from './telemetry';
import { LapTelemetry } from '../types/f1';

const lap = (duration: number, speed: number): LapTelemetry => ({
  driver_number: 1,
  lap_duration: duration,
  samples: [1, 2, 3].map((i) => ({ t: (duration / 4) * i, speed })),
});

describe('telemetry alignment', () => {
  const a = buildTrace(lap(80, 270));
  const b = buildTrace(lap(80.4, 260));

  it('integrates speed into metres', () => {
    expect(a.length).toBeCloseTo(6000, 6);
  });

  it('starts at zero and ends at the official lap time gap', () => {
    expect(deltaAt(a, b, 0)).toBe(0);
    expect(deltaAt(a, b, 1)).toBeCloseTo(0.4, 9);
  });

  it('splits the gap into mini sectors that add up to it', () => {
    const parts = miniSectors(a, b, 20);
    expect(parts).toHaveLength(20);
    expect(parts.reduce((x, y) => x + y, 0)).toBeCloseTo(0.4, 9);
  });

  it('clamps interpolation outside the range', () => {
    expect(interpolate([0, 1], [5, 7], -1)).toBe(5);
    expect(interpolate([0, 1], [5, 7], 2)).toBe(7);
  });
});
