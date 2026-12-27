/** Pure helpers of the Strategy tab: editing hypothetical strategies and formatting. */
import {
  DriverRaceStatus,
  DryCompound,
  Session,
  StrategyAnalysis,
  StrategyChange,
  StrategyLap,
  StrategyRaceDriver,
  StrategyStopInput,
  TyreCompound,
} from '../types/f1';

export const DRY_COMPOUNDS: DryCompound[] = ['SOFT', 'MEDIUM', 'HARD'];

/** F1 convention; every use also shows the letter. */
export const COMPOUND_STYLE: Record<TyreCompound, { letter: string; colour: string }> = {
  SOFT: { letter: 'S', colour: '#FF4040' },
  MEDIUM: { letter: 'M', colour: '#FFD12E' },
  HARD: { letter: 'H', colour: '#F4F4F5' },
  INTERMEDIATE: { letter: 'I', colour: '#43B047' },
  WET: { letter: 'W', colour: '#3B8EEA' },
};

/** Finished, not cancelled Grands Prix, newest first. */
export function finishedRaces(sessions: Session[], now: Date): Session[] {
  return sessions
    .filter((s) => s.session_name === 'Race' && !s.is_cancelled && new Date(s.date_end ?? s.date_start) <= now)
    .sort((a, b) => b.date_start.localeCompare(a.date_start));
}

/** The strategy the driver really drove, in the shape of a change. */
export function realChange(driver: StrategyRaceDriver): StrategyChange {
  return {
    driver_number: driver.driver_number,
    // Only editable (dry-race) drivers are ever sent
    start_compound: (driver.stints[0]?.compound ?? 'MEDIUM') as DryCompound,
    stops: driver.stops.map((s) => ({ lap: s.lap, compound: s.compound as DryCompound })),
  };
}

export function sameChange(a: StrategyChange, b: StrategyChange): boolean {
  return (
    a.driver_number === b.driver_number &&
    a.start_compound === b.start_compound &&
    a.stops.length === b.stops.length &&
    a.stops.every((s, i) => s.lap === b.stops[i].lap && s.compound === b.stops[i].compound)
  );
}

/** Edits that differ from reality, in a stable order: the request body. */
export function activeChanges(
  drivers: StrategyRaceDriver[],
  edits: Record<number, StrategyChange>,
): StrategyChange[] {
  return drivers
    .filter((d) => d.editable && edits[d.driver_number] && !sameChange(edits[d.driver_number], realChange(d)))
    .map((d) => edits[d.driver_number])
    .sort((a, b) => a.driver_number - b.driver_number);
}

/** Allowed in-laps of one stop: between its neighbours and 1 to laps - 1. */
export function stopBounds(change: StrategyChange, index: number, laps: number): [number, number] {
  const min = index > 0 ? change.stops[index - 1].lap + 1 : 1;
  const max = index < change.stops.length - 1 ? change.stops[index + 1].lap - 1 : laps - 1;
  return [min, max];
}

export function moveStop(change: StrategyChange, index: number, lap: number, laps: number): StrategyChange {
  const [min, max] = stopBounds(change, index, laps);
  const next = Math.min(max, Math.max(min, Math.round(lap)));
  if (next === change.stops[index].lap) return change;
  return { ...change, stops: change.stops.map((s, i) => (i === index ? { ...s, lap: next } : s)) };
}

export function removeStop(change: StrategyChange, index: number): StrategyChange {
  return { ...change, stops: change.stops.filter((_, i) => i !== index) };
}

/** Stint 0 is the start, stint i the set fitted at stop i - 1. */
export function setCompound(change: StrategyChange, stint: number, compound: DryCompound): StrategyChange {
  if (stint === 0) return { ...change, start_compound: compound };
  return { ...change, stops: change.stops.map((s, i) => (i === stint - 1 ? { ...s, compound } : s)) };
}

/**
 * Splits the longest stint in half. The new set is a usable compound, preferably
 * another than the stint's. Null when no stint is long enough or nothing is usable.
 */
export function addStop(change: StrategyChange, laps: number, usable: DryCompound[]): StrategyChange | null {
  const bounds = [0, ...change.stops.map((s) => s.lap), laps];
  let best = 0;
  for (let i = 1; i < bounds.length - 1; i += 1) {
    if (bounds[i + 1] - bounds[i] > bounds[best + 1] - bounds[best]) best = i;
  }
  if (bounds[best + 1] - bounds[best] < 2 || usable.length === 0) return null;
  const current = best === 0 ? change.start_compound : change.stops[best - 1].compound;
  const stop: StrategyStopInput = {
    lap: Math.floor((bounds[best] + bounds[best + 1]) / 2),
    compound: usable.find((c) => c !== current) ?? usable[0],
  };
  return { ...change, stops: [...change.stops.slice(0, best), stop, ...change.stops.slice(best)] };
}

/** Why a compound cannot be newly chosen in this race, else null. */
export function compoundBlock(analysis: StrategyAnalysis, compound: DryCompound): string | null {
  const c = analysis.compounds.find((x) => x.compound === compound);
  if (!c) return `${compound} was not used enough in this race to simulate it.`;
  return c.usable ? null : (c.reason ?? `${compound} cannot be simulated in this race.`);
}

export function usableCompounds(analysis: StrategyAnalysis): DryCompound[] {
  return DRY_COMPOUNDS.filter((c) => compoundBlock(analysis, c) === null);
}

export interface BarStint {
  compound: TyreCompound;
  lap_start: number;
  lap_end: number;
}

/** Stint laps of a planned strategy: stop on lap N, new set from N + 1. */
export function toStints(change: StrategyChange, laps: number): BarStint[] {
  return [change.start_compound, ...change.stops.map((s) => s.compound)].map((compound, i) => ({
    compound,
    lap_start: i === 0 ? 1 : change.stops[i - 1].lap + 1,
    lap_end: i === change.stops.length ? laps : change.stops[i].lap,
  }));
}

/** One row of the actual classification, with the gap rebuilt from the timing. */
export interface ActualRow {
  driver: StrategyRaceDriver;
  position: number | null;
  gap_s: number | null;
  laps_down: number | null;
}

export function actualClassification(analysis: StrategyAnalysis): ActualRow[] {
  const winner = analysis.drivers.find((d) => d.real_position === 1);
  return [...analysis.drivers]
    .sort(
      (a, b) => (a.real_position ?? 999) - (b.real_position ?? 999) || b.laps_completed - a.laps_completed,
    )
    .map((driver) => {
      const ranked = driver.real_position !== null;
      const lapsDown = ranked && winner ? winner.laps_completed - driver.laps_completed : null;
      const last: StrategyLap | undefined = driver.laps[driver.laps.length - 1];
      const gap =
        lapsDown === 0 && last?.gap_to_leader_s != null
          ? last.gap_to_leader_s + (driver.time_correction_s ?? 0) - (winner?.time_correction_s ?? 0)
          : null;
      return { driver, position: driver.real_position, gap_s: gap, laps_down: lapsDown };
    });
}

export const formatPosition = (p: number | null | undefined) => (p == null ? '—' : `P${p}`);

/** Why a driver has no finishing position. */
export function unplacedLabel(status: DriverRaceStatus): string {
  if (status === 'dns') return 'DNS';
  if (status === 'dsq') return 'DSQ';
  return status === 'retired' ? 'DNF' : 'NC';
}

export function formatRaceGap(
  status: DriverRaceStatus,
  position: number | null,
  gap: number | null,
  lapsDown: number | null,
): string {
  if (position === null) return unplacedLabel(status);
  if (lapsDown !== null && lapsDown > 0) return `+${lapsDown} lap${lapsDown > 1 ? 's' : ''}`;
  if (position === 1) return 'Winner';
  return gap === null ? '—' : `+${gap.toFixed(1)}s`;
}

export function formatRange(p10: number | null, p90: number | null): string {
  if (p10 === null || p90 === null) return '—';
  return p10 === p90 ? `P${p10}` : `P${p10} to P${p90}`;
}

/** Race-time change, negative = faster than the actual race. */
export function formatTimeChange(s: number | null): string {
  if (s === null) return '—';
  if (Math.abs(s) < 0.05) return 'no time change';
  return `${Math.abs(s).toFixed(1)} s ${s < 0 ? 'faster' : 'slower'}`;
}

export function formatTimeRange(p10: number | null, p90: number | null): string {
  if (p10 === null || p90 === null) return '—';
  if (p90 <= 0) return `${Math.abs(p90).toFixed(1)} to ${Math.abs(p10).toFixed(1)} s faster`;
  if (p10 >= 0) return `${p10.toFixed(1)} to ${p90.toFixed(1)} s slower`;
  return `${Math.abs(p10).toFixed(1)} s faster to ${p90.toFixed(1)} s slower`;
}

/** Refusals start with the driver's acronym ("PIA: …" or "PIA cannot …"). */
export function refusedDriver(message: string, drivers: StrategyRaceDriver[]): number | null {
  const hit = drivers.find((d) => {
    const who = d.name_acronym ?? `Car ${d.driver_number}`;
    return message.startsWith(`${who}:`) || message.startsWith(`${who} `);
  });
  return hit?.driver_number ?? null;
}
