import { useRef, useState, type CSSProperties } from 'react';
import { StrategyChange, StrategyNeutralisation } from '../../types/f1';
import { BarStint, COMPOUND_STYLE, moveStop, stopBounds, toStints } from '../../utils/strategy';
import { FOCUS } from './shared';

const HATCH: CSSProperties = {
  backgroundImage: 'repeating-linear-gradient(135deg, rgba(251,191,36,0.55) 0 2px, transparent 2px 6px)',
};

const pct = (lap: number, raceLaps: number) => `${(lap / raceLaps) * 100}%`;

/** Safety-car and VSC periods, hatched behind the labels of a lap axis. */
function Windows({ windows, raceLaps }: { windows: StrategyNeutralisation[]; raceLaps: number }) {
  return (
    <>
      {windows.map((w, i) => {
        if (w.lap_start === null) return null;
        const end = w.until_finish ? raceLaps : (w.lap_end ?? w.lap_start);
        return (
          <span
            key={i}
            aria-hidden
            className="pointer-events-none absolute inset-y-0 border-x border-amber-400/60"
            style={{ ...HATCH, left: pct(w.lap_start - 1, raceLaps), width: pct(end - w.lap_start + 1, raceLaps) }}
          />
        );
      })}
    </>
  );
}

/** One strategy as a bar over the race distance. */
function Segments({ stints, raceLaps }: { stints: BarStint[]; raceLaps: number }) {
  return (
    <>
      {stints.map((s, i) => {
        const { letter, colour } = COMPOUND_STYLE[s.compound];
        const laps = s.lap_end - s.lap_start + 1;
        return (
          <span
            key={i}
            title={`${s.compound}, laps ${s.lap_start} to ${s.lap_end}`}
            className="absolute inset-y-0 flex items-center justify-center overflow-hidden border-b-[3px] text-caption font-semibold leading-none text-white"
            style={{
              left: pct(s.lap_start - 1, raceLaps),
              width: `calc(${pct(laps, raceLaps)} - 2px)`,
              borderColor: colour,
              backgroundColor: `${colour}2E`,
            }}
          >
            {laps / raceLaps > 0.035 ? letter : null}
          </span>
        );
      })}
    </>
  );
}

const Row = ({ label, children }: { label: string; children: React.ReactNode }) => (
  <div className="flex items-center gap-2">
    <span className="w-14 shrink-0 whitespace-nowrap text-caption font-semibold uppercase text-zinc-400">{label}</span>
    <div className="min-w-0 flex-1">{children}</div>
  </div>
);

/** The strategy actually driven. */
export function ActualBar({
  stints,
  raceLaps,
  windows,
  label = 'Actual',
}: {
  stints: BarStint[];
  raceLaps: number;
  windows: StrategyNeutralisation[];
  label?: string;
}) {
  return (
    <Row label={label}>
      <div
        className="relative h-5 rounded-sm bg-white/[0.03]"
        role="img"
        aria-label={`Actual strategy: ${stints.map((s) => `${s.compound.toLowerCase()} laps ${s.lap_start} to ${s.lap_end}`).join(', ') || 'no reliable tyre data'}`}
      >
        {stints.length ? (
          <Segments stints={stints} raceLaps={raceLaps} />
        ) : (
          <span className="block text-center text-caption text-zinc-400">No reliable tyre data</span>
        )}
        <Windows windows={windows} raceLaps={raceLaps} />
      </div>
    </Row>
  );
}

/** Lap numbers under the bars, with the SC and VSC periods named. */
export function LapAxis({ raceLaps, windows }: { raceLaps: number; windows: StrategyNeutralisation[] }) {
  const ticks = [1];
  for (let lap = 10; lap < raceLaps - 4; lap += 10) ticks.push(lap);
  ticks.push(raceLaps);
  // Each period's name sits centred under its hatched zone
  const named = windows.flatMap((w) =>
    w.lap_start === null
      ? []
      : [{ type: w.type, mid: (w.lap_start - 1 + (w.until_finish ? raceLaps : (w.lap_end ?? w.lap_start))) / 2 }],
  );
  // A period's name replaces the lap numbers it would cover
  const clear = ticks.filter((t) => !named.some((n) => Math.abs(t - n.mid) < raceLaps * 0.07));
  return (
    <Row label="Lap">
      <div className="relative h-4 font-mono text-caption tabular-nums text-zinc-400">
        {clear.map((t) => (
          <span
            key={t}
            className={`absolute top-0 ${t === 1 ? '' : t === raceLaps ? '-translate-x-full' : '-translate-x-1/2'}`}
            style={{ left: t === 1 ? 0 : pct(t, raceLaps) }}
          >
            {t}
          </span>
        ))}
        {named.map((n, i) => (
          <span
            key={i}
            className="absolute top-0 -translate-x-1/2 rounded-sm bg-[#231a04] px-1 font-semibold leading-4 text-amber-300"
            // Kept inside the axis for periods on the first or last lap
            style={{ left: `clamp(2ch, ${pct(n.mid, raceLaps)}, calc(100% - 2ch))` }}
          >
            {n.type}
          </span>
        ))}
      </div>
    </Row>
  );
}

/**
 * The hypothetical strategy with one draggable handle per stop. While dragging
 * only this bar changes; the stop is committed on release.
 */
export function EditBar({
  who,
  change,
  laps,
  raceLaps,
  windows,
  onChange,
  onRemove,
}: {
  who: string;
  change: StrategyChange;
  /** Laps the driver completed; the bar ends there */
  laps: number;
  raceLaps: number;
  windows: StrategyNeutralisation[];
  onChange: (next: StrategyChange) => void;
  onRemove: (index: number) => void;
}) {
  const track = useRef<HTMLDivElement>(null);
  // The ref is read on release, which can come before the last move has rendered
  const drag = useRef<{ index: number; grab: number; next: StrategyChange } | null>(null);
  const [draft, setDraft] = useState<StrategyChange | null>(null);
  const [dragging, setDragging] = useState<number | null>(null);
  const shown = draft ?? change;

  const lapAt = (clientX: number) => {
    const box = track.current!.getBoundingClientRect();
    return ((clientX - box.left) / box.width) * raceLaps;
  };

  const onKey = (e: React.KeyboardEvent, index: number) => {
    const lap = change.stops[index].lap;
    const [min, max] = stopBounds(change, index, laps);
    const steps: Record<string, number> = {
      ArrowLeft: lap - 1,
      ArrowDown: lap - 1,
      ArrowRight: lap + 1,
      ArrowUp: lap + 1,
      PageDown: lap - 5,
      PageUp: lap + 5,
      Home: min,
      End: max,
    };
    if (e.key in steps) {
      e.preventDefault();
      onChange(moveStop(change, index, steps[e.key], laps));
    } else if (e.key === 'Delete' || e.key === 'Backspace') {
      e.preventDefault();
      onRemove(index);
    }
  };

  const move = (clientX: number) => {
    const d = drag.current;
    if (!d) return;
    d.next = moveStop(d.next, d.index, lapAt(clientX - d.grab), laps);
    setDraft(d.next);
  };

  const finish = (commit: boolean) => {
    if (commit && drag.current && drag.current.next !== change) onChange(drag.current.next);
    drag.current = null;
    setDraft(null);
    setDragging(null);
  };

  return (
    <Row label="What-if">
      <div ref={track} className="relative my-1 h-7 select-none rounded-sm bg-white/[0.03]">
        <Segments stints={toStints(shown, laps)} raceLaps={raceLaps} />
        <Windows windows={windows} raceLaps={raceLaps} />
        {shown.stops.map((stop, i) => {
          const [min, max] = stopBounds(shown, i, laps);
          return (
            // Keyed by stop index so keyboard focus survives a move
            <div
              key={i}
              role="slider"
              tabIndex={0}
              aria-label={`${who} stop ${i + 1}`}
              aria-valuemin={min}
              aria-valuemax={max}
              aria-valuenow={stop.lap}
              aria-valuetext={`In-lap ${stop.lap}, then ${stop.compound.toLowerCase()}`}
              onKeyDown={(e) => onKey(e, i)}
              onPointerDown={(e) => {
                e.preventDefault();
                e.currentTarget.focus();
                e.currentTarget.setPointerCapture(e.pointerId);
                // Keep the offset between pointer and handle so grabbing off-centre does not move the stop
                const box = e.currentTarget.getBoundingClientRect();
                drag.current = { index: i, grab: e.clientX - (box.left + box.width / 2), next: change };
                setDragging(i);
              }}
              onPointerMove={(e) => drag.current?.index === i && move(e.clientX)}
              onPointerUp={() => finish(true)}
              onPointerCancel={() => finish(false)}
              className={`group absolute -inset-y-1.5 z-10 flex w-6 -translate-x-1/2 cursor-ew-resize touch-none justify-center rounded ${FOCUS} focus-visible:z-20`}
              style={{ left: pct(stop.lap, raceLaps) }}
            >
              <span className="h-full w-1 rounded-full bg-white shadow-[0_0_0_1px_rgba(0,0,0,0.8)] group-hover:w-1.5" />
              <span
                className={`pointer-events-none absolute -top-4 rounded bg-black/90 px-1 font-mono text-caption tabular-nums leading-4 text-white ${
                  dragging === i ? '' : 'hidden group-hover:block group-focus-visible:block'
                }`}
              >
                L{stop.lap}
              </span>
            </div>
          );
        })}
      </div>
    </Row>
  );
}
