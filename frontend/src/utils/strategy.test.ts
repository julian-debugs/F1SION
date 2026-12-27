import { describe, expect, it } from 'vitest';
import { Session, StrategyAnalysis, StrategyChange, StrategyRaceDriver } from '../types/f1';
import {
  actualClassification,
  activeChanges,
  addStop,
  compoundBlock,
  finishedRaces,
  formatRaceGap,
  formatTimeRange,
  moveStop,
  realChange,
  refusedDriver,
  removeStop,
  setCompound,
  stopBounds,
  toStints,
} from './strategy';

const driver = (over: Partial<StrategyRaceDriver> = {}): StrategyRaceDriver => ({
  driver_number: 81,
  name_acronym: 'PIA',
  full_name: null,
  team_name: null,
  team_colour: null,
  real_position: 2,
  status: 'classified',
  laps_completed: 53,
  editable: true,
  editable_reason: null,
  note: null,
  // A stint row split by a pit-lane passage must not count as a stop
  stints: [
    { compound: 'MEDIUM', lap_start: 1, lap_end: 18, tyre_age_at_start: 0 },
    { compound: 'HARD', lap_start: 19, lap_end: 53, tyre_age_at_start: 0 },
  ],
  stops: [{ lap: 18, status: 'green', compound: 'HARD', time_lost_s: 23 }],
  pit_lane_passages: [30],
  time_correction_s: null,
  time_correction_source: null,
  laps: [],
  ...over,
});

const plan: StrategyChange = {
  driver_number: 81,
  start_compound: 'SOFT',
  stops: [
    { lap: 15, compound: 'MEDIUM' },
    { lap: 35, compound: 'HARD' },
  ],
};

describe('realChange and activeChanges', () => {
  it('takes stops from the stop list, so an untouched driver equals reality', () => {
    const d = driver();
    expect(realChange(d)).toEqual({ driver_number: 81, start_compound: 'MEDIUM', stops: [{ lap: 18, compound: 'HARD' }] });
    expect(activeChanges([d], { 81: realChange(d) })).toEqual([]);
  });

  it('sends only edits that differ, also after moving a stop back', () => {
    const d = driver();
    const moved = moveStop(realChange(d), 0, 25, 53);
    expect(activeChanges([d], { 81: moved })).toEqual([moved]);
    expect(activeChanges([d], { 81: moveStop(moved, 0, 18, 53) })).toEqual([]);
  });

  it('ignores drivers who cannot be edited', () => {
    const d = driver({ editable: false });
    expect(activeChanges([d], { 81: plan })).toEqual([]);
  });
});

describe('editing stops', () => {
  it('keeps stops between their neighbours and inside lap 1 to laps - 1', () => {
    expect(stopBounds(plan, 0, 53)).toEqual([1, 34]);
    expect(stopBounds(plan, 1, 53)).toEqual([16, 52]);
    expect(moveStop(plan, 0, 99, 53).stops[0].lap).toBe(34);
    expect(moveStop(plan, 0, -3, 53).stops[0].lap).toBe(1);
    expect(moveStop(plan, 1, 15, 53).stops[1].lap).toBe(16);
  });

  it('splits the longest stint with another usable compound', () => {
    const next = addStop(plan, 53, ['SOFT', 'HARD']);
    // Stints are 15, 20 and 18 laps: the middle one (MEDIUM) is split
    expect(next?.stops.map((s) => s.lap)).toEqual([15, 25, 35]);
    expect(next?.stops[1].compound).toBe('SOFT');
  });

  it('refuses a stop when there is no room or no usable compound', () => {
    expect(addStop({ ...plan, stops: [{ lap: 1, compound: 'HARD' }] }, 2, ['HARD'])).toBeNull();
    expect(addStop(plan, 53, [])).toBeNull();
  });

  it('adds to a zero-stop strategy', () => {
    expect(addStop({ ...plan, stops: [] }, 53, ['SOFT', 'HARD'])?.stops).toEqual([{ lap: 26, compound: 'HARD' }]);
  });

  it('removes a stop and changes compounds by stint', () => {
    expect(removeStop(plan, 0).stops).toEqual([{ lap: 35, compound: 'HARD' }]);
    expect(setCompound(plan, 0, 'HARD').start_compound).toBe('HARD');
    expect(setCompound(plan, 2, 'SOFT').stops[1]).toEqual({ lap: 35, compound: 'SOFT' });
  });

  it('starts the new stint on the lap after the in-lap', () => {
    expect(toStints(plan, 53).map((s) => [s.lap_start, s.lap_end])).toEqual([
      [1, 15],
      [16, 35],
      [36, 53],
    ]);
  });
});

describe('race data', () => {
  const analysis = {
    compounds: [
      { compound: 'SOFT', usable: false, reason: 'Too little SOFT running.' },
      { compound: 'MEDIUM', usable: true, reason: null },
    ],
    drivers: [
      driver({ time_correction_s: 5, laps: [{ lap: 53, position: 2, gap_to_leader_s: 3 }] }),
      driver({ driver_number: 12, name_acronym: 'ANT', real_position: 1 }),
      driver({ driver_number: 18, name_acronym: 'STR', real_position: null, laps_completed: 30 }),
    ],
  } as unknown as StrategyAnalysis; // only the fields the helpers read

  it('explains blocked compounds', () => {
    expect(compoundBlock(analysis, 'SOFT')).toBe('Too little SOFT running.');
    expect(compoundBlock(analysis, 'HARD')).toContain('not used enough');
    expect(compoundBlock(analysis, 'MEDIUM')).toBeNull();
  });

  it('orders the actual result and applies time corrections', () => {
    const rows = actualClassification(analysis);
    expect(rows.map((r) => r.driver.name_acronym)).toEqual(['ANT', 'PIA', 'STR']);
    expect(rows[1].gap_s).toBe(8);
    expect(rows[2].gap_s).toBeNull();
    expect(formatRaceGap('retired', rows[2].position, rows[2].gap_s, rows[2].laps_down)).toBe('DNF');
    expect(formatRaceGap('dns', null, null, null)).toBe('DNS');
    expect(formatRaceGap('dsq', null, null, null)).toBe('DSQ');
    expect(formatRaceGap('not_classified', null, null, null)).toBe('NC');
  });

  it('routes a refusal to its driver', () => {
    expect(refusedDriver('PIA: HARD would run 46 laps.', analysis.drivers)).toBe(81);
    expect(refusedDriver('ANT cannot be edited: retired', analysis.drivers)).toBe(12);
    expect(refusedDriver('OpenF1 is unavailable', analysis.drivers)).toBeNull();
  });

  it('lists only finished, held Grands Prix, newest first', () => {
    const s = (key: number, date: string, over: Partial<Session> = {}) =>
      ({ session_key: key, session_name: 'Race', date_start: date, date_end: date, ...over }) as Session;
    const list = [
      s(1, '2026-03-01'),
      s(2, '2026-05-01'),
      s(3, '2026-04-01', { is_cancelled: true }),
      s(4, '2027-04-01'),
      s(5, '2026-04-02', { session_name: 'Sprint' }),
    ];
    expect(finishedRaces(list, new Date('2026-12-01')).map((x) => x.session_key)).toEqual([2, 1]);
  });

  it('words a time range around zero', () => {
    expect(formatTimeRange(-8.5, -5.2)).toBe('5.2 to 8.5 s faster');
    expect(formatTimeRange(-9, 14.9)).toBe('9.0 s faster to 14.9 s slower');
    expect(formatTimeRange(null, 1)).toBe('—');
  });
});
