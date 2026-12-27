import { useCallback, useState } from 'react';
import { TyreCompound } from '../../types/f1';
import { COMPOUND_STYLE } from '../../utils/strategy';

export const FALLBACK_COLOUR = '#9CA3AF';

export const FOCUS = 'focus:outline-none focus-visible:ring-2 focus-visible:ring-white/60';

/** Small square button used for steppers and row actions. */
export const BUTTON = `glass-control inline-flex h-9 min-w-9 lg:h-7 lg:min-w-7 items-center justify-center gap-1 rounded-md px-1.5 text-caption font-semibold text-zinc-200 hover:text-white disabled:cursor-not-allowed disabled:opacity-35 ${FOCUS}`;

/** Tyre marker: coloured ring plus compound letter. */
export function TyreBadge({ compound }: { compound: TyreCompound }) {
  const { letter, colour } = COMPOUND_STYLE[compound];
  return (
    <span
      role="img"
      aria-label={compound.toLowerCase()}
      className="inline-flex h-5 w-5 shrink-0 items-center justify-center rounded-full border-2 text-caption font-semibold leading-none text-white"
      style={{ borderColor: colour }}
    >
      {letter}
    </span>
  );
}

/** Size of an element, so SVG charts draw 1:1 and text is never scaled. */
export function useSize<T extends HTMLElement>(): [(node: T | null) => void, { width: number; height: number }] {
  const [size, setSize] = useState({ width: 0, height: 0 });
  const [observer] = useState(
    () =>
      new ResizeObserver(([entry]) =>
        setSize({ width: Math.floor(entry.contentRect.width), height: Math.floor(entry.contentRect.height) }),
      ),
  );
  const ref = useCallback(
    (node: T | null) => {
      observer.disconnect();
      if (node) observer.observe(node);
    },
    [observer],
  );
  return [ref, size];
}
