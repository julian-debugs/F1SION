import { useEffect, useRef } from 'react';
import { AlertTriangle, ChevronLeft, ChevronRight, Plus, RotateCcw, Trash2, X } from 'lucide-react';
import { DryCompound, StrategyAnalysis, StrategyChange, StrategyRaceDriver } from '../../types/f1';
import {
  addStop,
  COMPOUND_STYLE,
  compoundBlock,
  DRY_COMPOUNDS,
  moveStop,
  realChange,
  removeStop,
  sameChange,
  setCompound,
  stopBounds,
  unplacedLabel,
  usableCompounds,
} from '../../utils/strategy';
import { BLOCK, ERROR_BOX, ICON, T_CAPTION, T_TITLE } from '../detailStyles';
import { ActualBar, EditBar, LapAxis } from './StintBar';
import { BUTTON, FALLBACK_COLOUR, FOCUS } from './shared';

function CompoundSwitch({
  analysis,
  label,
  value,
  real,
  onChange,
}: {
  analysis: StrategyAnalysis;
  label: string;
  value: DryCompound;
  /** The compound really used in this stint; always selectable */
  real: DryCompound | null;
  onChange: (c: DryCompound) => void;
}) {
  return (
    <span role="group" aria-label={label} className="flex gap-0.5">
      {DRY_COMPOUNDS.map((c) => {
        const block = c === real || c === value ? null : compoundBlock(analysis, c);
        const { letter, colour } = COMPOUND_STYLE[c];
        const selected = c === value;
        return (
          <button
            key={c}
            type="button"
            aria-pressed={selected}
            aria-disabled={block !== null}
            aria-label={block ? `${c.toLowerCase()} unavailable: ${block}` : c.toLowerCase()}
            title={block ?? c}
            onClick={() => !block && onChange(c)}
            className={`h-9 w-9 lg:h-7 lg:w-7 rounded-full border-2 text-caption font-semibold leading-none ${FOCUS} ${
              block ? 'cursor-not-allowed line-through opacity-30' : selected ? 'text-black' : 'text-zinc-300 opacity-70 hover:opacity-100'
            }`}
            style={{ borderColor: colour, backgroundColor: selected ? colour : 'transparent' }}
          >
            {letter}
          </button>
        );
      })}
    </span>
  );
}

function DriverCard({
  analysis,
  driver,
  change,
  refusal,
  onChange,
  onClose,
}: {
  analysis: StrategyAnalysis;
  driver: StrategyRaceDriver;
  change: StrategyChange;
  refusal: string | null;
  onChange: (next: StrategyChange) => void;
  onClose: () => void;
}) {
  const who = driver.name_acronym ?? `Car ${driver.driver_number}`;
  const real = realChange(driver);
  const edited = !sameChange(change, real);
  const laps = driver.laps_completed;
  const added = addStop(change, laps, usableCompounds(analysis));
  const stints = [change.start_compound, ...change.stops.map((s) => s.compound)];
  const realStints = [real.start_compound, ...real.stops.map((s) => s.compound)];
  const remove = (i: number) => onChange(removeStop(change, i));
  const alert = useRef<HTMLParagraphElement>(null);
  // The editor scrolls on wide screens: bring a refusal into view
  useEffect(() => {
    if (refusal) alert.current?.scrollIntoView({ block: 'nearest' });
  }, [refusal]);

  return (
    <section
      aria-label={`Strategy of ${who}`}
      className={`${BLOCK} p-2 ${refusal ? 'border-red-500/50' : ''}`}
    >
      <div className="mb-1 flex flex-wrap items-center gap-x-2 gap-y-1">
        <span className="h-4 w-1 rounded-full" style={{ backgroundColor: driver.team_colour ?? FALLBACK_COLOUR }} />
        <span className="text-heading font-semibold text-white">{who}</span>
        <span className={`${T_CAPTION} truncate`}>
          {driver.team_name ?? '—'} · actual {driver.real_position === null ? unplacedLabel(driver.status) : `P${driver.real_position}`}
        </span>
        {edited && <span className="rounded border border-dashed border-violet-200/50 px-1 text-caption font-semibold text-violet-100">CHANGED</span>}
        <span className="ml-auto flex gap-1">
          <button type="button" className={BUTTON} disabled={!added} onClick={() => added && onChange(added)}>
            <Plus size={ICON.sm} aria-hidden /> Stop
          </button>
          <button type="button" className={BUTTON} disabled={!edited} onClick={() => onChange(real)} aria-label={`Reset ${who} to the actual strategy`}>
            <RotateCcw size={ICON.sm} aria-hidden /> Reset
          </button>
          <button type="button" className={BUTTON} onClick={onClose} aria-label={`Remove ${who} from the editor`}>
            <X size={ICON.sm} aria-hidden />
          </button>
        </span>
      </div>

      <ActualBar stints={driver.stints} raceLaps={analysis.race_laps} windows={analysis.neutralisations} />
      <EditBar
        who={who}
        change={change}
        laps={laps}
        raceLaps={analysis.race_laps}
        windows={analysis.neutralisations}
        onChange={onChange}
        onRemove={remove}
      />
      <LapAxis raceLaps={analysis.race_laps} windows={analysis.neutralisations} />

      <ol className="mt-1 flex flex-wrap gap-1.5">
        {stints.map((compound, i) => {
          const stop = i === 0 ? null : change.stops[i - 1];
          const [min, max] = stop ? stopBounds(change, i - 1, laps) : [0, 0];
          return (
            <li key={i} className="flex items-center gap-1.5 rounded-lg border border-white/[0.07] bg-white/[0.02] py-1 pl-2 pr-1">
              {stop ? (
                <>
                  <button
                    type="button"
                    className={BUTTON}
                    disabled={stop.lap <= min}
                    onClick={() => onChange(moveStop(change, i - 1, stop.lap - 1, laps))}
                    aria-label={`${who} stop ${i} one lap earlier`}
                  >
                    <ChevronLeft size={ICON.sm} aria-hidden />
                  </button>
                  <span className="w-12 text-center font-mono text-body tabular-nums text-white" title={`Stop ${i}: in-lap ${stop.lap}, new tyres from lap ${stop.lap + 1}`}>
                    L{stop.lap}
                  </span>
                  <button
                    type="button"
                    className={BUTTON}
                    disabled={stop.lap >= max}
                    onClick={() => onChange(moveStop(change, i - 1, stop.lap + 1, laps))}
                    aria-label={`${who} stop ${i} one lap later`}
                  >
                    <ChevronRight size={ICON.sm} aria-hidden />
                  </button>
                </>
              ) : (
                <span className={`${T_CAPTION} font-semibold uppercase`}>Start</span>
              )}
              <CompoundSwitch
                analysis={analysis}
                label={`${who} ${i === 0 ? 'start' : `stint ${i + 1}`} tyre`}
                value={compound}
                real={realStints[i] ?? null}
                onChange={(c) => onChange(setCompound(change, i, c))}
              />
              {stop && (
                <button type="button" className={BUTTON} onClick={() => remove(i - 1)} aria-label={`Remove ${who} stop ${i}`}>
                  <Trash2 size={ICON.sm} aria-hidden />
                </button>
              )}
            </li>
          );
        })}
      </ol>

      {driver.note && <p className={`${T_CAPTION} mt-1`}>{driver.note}</p>}
      {refusal && (
        <p ref={alert} role="alert" className={`${ERROR_BOX} mt-1.5 flex items-start gap-2 px-2.5 py-1.5 text-body`}>
          <AlertTriangle size={ICON.md} className="mt-0.5 shrink-0" aria-hidden />
          <span>Not simulated. {refusal}</span>
        </p>
      )}
    </section>
  );
}

interface StintEditorProps {
  analysis: StrategyAnalysis;
  /** Driver numbers open in the editor */
  open: number[];
  edits: Record<number, StrategyChange>;
  refusal: { driver: number | null; message: string } | null;
  onToggle: (driverNumber: number) => void;
  onEdit: (change: StrategyChange) => void;
  /** Explains why a driver cannot be edited */
  notice: string | null;
  onNotice: (text: string) => void;
}

export function StintEditor({ analysis, open, edits, refusal, onToggle, onEdit, notice, onNotice }: StintEditorProps) {
  const byResult = [...analysis.drivers].sort((a, b) => (a.real_position ?? 999) - (b.real_position ?? 999));

  if (!analysis.supported) {
    return (
      <>
        <h2 className={T_TITLE}>Actual strategies</h2>
        <p role="status" className="flex items-start gap-2 rounded-xl border border-amber-500/40 bg-amber-500/10 px-3 py-2 text-body text-amber-200">
          <AlertTriangle size={ICON.md} className="mt-0.5 shrink-0" aria-hidden />
          <span>This race cannot be simulated. {analysis.reason}</span>
        </p>
        <div className="space-y-1">
          {byResult.map((d) => (
            <ActualBar
              key={d.driver_number}
              stints={d.stints}
              raceLaps={analysis.race_laps}
              windows={analysis.neutralisations}
              label={d.name_acronym ?? `${d.driver_number}`}
            />
          ))}
          <LapAxis raceLaps={analysis.race_laps} windows={analysis.neutralisations} />
        </div>
      </>
    );
  }

  return (
    <>
      <div className="flex items-baseline justify-between gap-2">
        <h2 className={T_TITLE}>Strategy editor</h2>
        <span className={T_CAPTION}>Pick drivers, then drag a stop</span>
      </div>
      <div className="flex flex-wrap gap-1" role="group" aria-label="Drivers to edit">
        {byResult.map((d) => {
          const on = open.includes(d.driver_number);
          const who = d.name_acronym ?? `${d.driver_number}`;
          const colour = d.team_colour ?? FALLBACK_COLOUR;
          return (
            <button
              key={d.driver_number}
              type="button"
              aria-pressed={on}
              aria-disabled={!d.editable}
              aria-label={d.editable ? `Edit ${who}` : `${who} cannot be edited: ${d.editable_reason}`}
              title={d.editable ? (d.full_name ?? who) : (d.editable_reason ?? '')}
              onClick={() => (d.editable ? onToggle(d.driver_number) : onNotice(`${who} cannot be edited: ${d.editable_reason}`))}
              className={`flex h-9 lg:h-7 items-center gap-1.5 rounded-md border px-1.5 text-caption font-semibold ${FOCUS} ${
                on ? 'border-white/50 bg-white/[0.14] text-white' : 'border-white/[0.07] bg-white/[0.02] text-zinc-300 hover:border-white/[0.2]'
              } ${d.editable ? '' : 'cursor-not-allowed border-dashed text-zinc-500'}`}
            >
              <span className="h-3.5 w-1 rounded-full" style={{ backgroundColor: colour, opacity: d.editable ? 1 : 0.35 }} />
              {who}
            </button>
          );
        })}
      </div>
      {notice && (
        <p role="status" className="text-caption text-amber-300">
          {notice}
        </p>
      )}
      {open.length === 0 && <p className={`${BLOCK} px-3 py-4 text-center text-body text-zinc-400`}>Pick a driver above to change tyres and pit stops.</p>}
      {open.map((n) => {
        const driver = analysis.drivers.find((d) => d.driver_number === n);
        if (!driver) return null;
        return (
          <DriverCard
            key={n}
            analysis={analysis}
            driver={driver}
            change={edits[n] ?? realChange(driver)}
            refusal={refusal?.driver === n ? refusal.message : null}
            onChange={onEdit}
            onClose={() => onToggle(n)}
          />
        );
      })}
    </>
  );
}
