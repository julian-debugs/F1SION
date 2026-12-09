import { describe, expect, it } from 'vitest';
import { formatGap, formatTimeMMSS, sectorTiming } from './driver';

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
