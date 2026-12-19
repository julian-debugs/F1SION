import { useRef, useState, type ReactNode } from 'react';
import { createPortal } from 'react-dom';
import { Info } from 'lucide-react';
import { ICON } from '../detailStyles';

const WIDTH = 320;

/** Info icon that shows a short explanation on hover, focus or tap. */
export function InfoBubble({ label, children }: { label: string; children: ReactNode }) {
  const ref = useRef<HTMLButtonElement>(null);
  const [at, setAt] = useState<{ left: number; top: number } | null>(null);

  const open = () => {
    const box = ref.current?.getBoundingClientRect();
    if (!box) return;
    const width = Math.min(WIDTH, window.innerWidth - 24);
    setAt({ left: Math.max(12, Math.min(box.left, window.innerWidth - width - 12)), top: box.bottom + 8 });
  };
  const close = () => setAt(null);

  return (
    <>
      <button
        ref={ref}
        type="button"
        aria-label={label}
        className="inline-flex cursor-help rounded-full p-1 text-zinc-400 hover:text-white focus:outline-none focus-visible:ring-2 focus-visible:ring-white/40"
        onMouseEnter={open}
        onMouseLeave={close}
        onFocus={open}
        onClick={open}
        onBlur={close}
        onKeyDown={(e) => e.key === 'Escape' && close()}
      >
        <Info size={ICON.md} />
      </button>
      {/* Portalled so no panel clips or covers it */}
      {at &&
        createPortal(
          <div
            role="tooltip"
            className="glass-strong pointer-events-none fixed z-[100] w-80 max-w-[calc(100vw-24px)] rounded-2xl p-4 text-body leading-relaxed text-zinc-200"
            style={at}
          >
            {children}
          </div>,
          document.body,
        )}
    </>
  );
}
