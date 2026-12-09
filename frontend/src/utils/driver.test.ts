import { describe, expect, it } from 'vitest';
import { buildStandings, formatGap, formatPosition, formatTimeMMSS, sectorTiming } from './driver';

describe('formatTimeMMSS', () => {
  it('formats seconds as M:SS.sss', () => {
    expect(formatTimeMMSS(64.314)).toBe('1:04.314');
    expect(formatTimeMMSS(0)).toBe('0:00.000');
    expect(formatTimeMMSS(125.5)).toBe('2:05.500');
  });

  it('returns zero placeholder for invalid input', () => {
    expect(formatTimeMMSS(NaN)).toBe('0:00.000');
    expect(formatTimeMMSS(Infinity)).toBe('0:00.000');
    expect(formatTimeMMSS(-1)).toBe('0:00.000');
  });
});

describe('formatGap', () => {
  it('prefixes a plus sign and clamps negatives', () => {
    expect(formatGap(0.304)).toBe('+0.304');
    expect(formatGap(-0.2)).toBe('+0.000');
    expect(formatGap(NaN)).toBe('');
  });
});

describe('sectorTiming', () => {
  it('is purple when matching or beating the benchmark', () => {
    expect(sectorTiming(20.0, 20.0)).toBe('purple');
    expect(sectorTiming(19.9, 20.0)).toBe('purple');
    expect(sectorTiming(20.0004, 20.0)).toBe('purple'); // within tolerance
  });

  it('is yellow when slower', () => {
    expect(sectorTiming(20.1, 20.0)).toBe('yellow');
  });

  it('is null when a value is missing', () => {
    expect(sectorTiming(undefined, 20)).toBeNull();
    expect(sectorTiming(20, undefined)).toBeNull();
    expect(sectorTiming(0, 20)).toBeNull();
  });
});

describe('buildStandings', () => {
  const d = (n: number, position?: number, no_classification?: boolean) => ({
    driver_number: n,
    position,
    no_classification,
  });

  it('puts drivers without a time last with no position', () => {
    const laps = new Map([[1, 80.1], [2, 80.5]]);
    const rows = buildStandings([d(31, 22), d(2, 2), d(1, 1)], laps);
    expect(rows.map((r) => r.driver.driver_number)).toEqual([1, 2, 31]);
    expect(rows.map((r) => r.position)).toEqual([1, 2, null]);
  });

  it('keeps API positions and respects no_classification', () => {
    const laps = new Map([[1, 80.1], [2, 79.9], [3, 81]]);
    const rows = buildStandings([d(3, 3, true), d(2, 2), d(1, 1)], laps);
    expect(rows.map((r) => r.position)).toEqual([1, 2, null]);
  });

  it('never invents a position when the API has none', () => {
    const laps = new Map([[5, 81], [6, 80]]);
    const rows = buildStandings([d(5), d(6, 1)], laps);
    expect(rows.map((r) => [r.driver.driver_number, r.position, r.classified])).toEqual([
      [6, 1, true],
      [5, null, true],
    ]);
  });

  it('treats no_classification as authoritative, even against a lap time', () => {
    const laps = new Map([[1, 80], [2, 81]]);
    const rows = buildStandings([d(1, 1, true), d(2, 2, false)], laps);
    expect(rows.map((r) => [r.driver.driver_number, r.classified, r.position])).toEqual([
      [2, true, 2],
      [1, false, null],
    ]);
  });

  it('uses API positions alone when no lap data exists at all', () => {
    const rows = buildStandings([d(2, 2), d(1, 1)], new Map());
    expect(rows.map((r) => r.position)).toEqual([1, 2]);
  });
});

describe('formatPosition', () => {
  it('renders a dash for no position', () => {
    expect(formatPosition(4)).toBe('P4');
    expect(formatPosition(null)).toBe('—');
  });
});
