import { memo, useId, useState } from 'react';
import { ChevronDown } from 'lucide-react';
import type { LucideIcon } from 'lucide-react';
import { BLOCK, T_CAPTION, T_TITLE } from './detailStyles';

/**
 * Uniform collapsible block for the detail column: fixed-height header
 * button (icon, title, optional right-aligned summary, chevron).
 * `wrapHeader` lets the caller wrap the button, e.g. in a hover card.
 */
export const CollapsibleSection = memo(function CollapsibleSection({
  icon: Icon,
  title,
  summary,
  defaultOpen = false,
  wrapHeader,
  children,
}: {
  icon: LucideIcon;
  title: string;
  summary?: string;
  defaultOpen?: boolean;
  wrapHeader?: (header: React.ReactNode) => React.ReactNode;
  children: React.ReactNode;
}) {
  const [open, setOpen] = useState(defaultOpen);
  const panelId = useId();
  const header = (
    <button
      type="button"
      onClick={() => setOpen((o) => !o)}
      aria-expanded={open}
      aria-controls={panelId}
      className={`w-full h-11 flex items-center gap-2 px-3 text-left transition-colors hover:bg-white/[0.04] focus-visible:outline focus-visible:outline-1 focus-visible:outline-white/40 ${T_TITLE} text-zinc-300`}
    >
      <Icon size={14} className="shrink-0 text-zinc-500" aria-hidden />
      <span className="truncate">{title}</span>
      {summary && (
        <span className={`ml-auto min-w-0 truncate normal-case font-normal tracking-normal ${T_CAPTION}`}>
          {summary}
        </span>
      )}
      <ChevronDown
        size={14}
        aria-hidden
        className={`shrink-0 transition-transform duration-200 ${summary ? '' : 'ml-auto'} ${open ? 'rotate-180' : ''}`}
      />
    </button>
  );
  return (
    <section className={`${BLOCK} overflow-hidden`}>
      {wrapHeader ? wrapHeader(header) : header}
      <div id={panelId} hidden={!open} className="px-3 pb-3 pt-1 space-y-2">
        {open && children}
      </div>
    </section>
  );
});
