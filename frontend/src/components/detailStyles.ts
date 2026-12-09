/**
 * Type scale and block tokens shared by the driver detail column.
 * Tailwind class strings only. Do not add ad-hoc text sizes in the detail
 * blocks; pick a tier from here.
 *
 *   TITLE    12px semibold caps  section titles
 *   LABEL    13px medium         row labels, body copy
 *   VALUE    13px mono tabular   numbers and timing values
 *   CAPTION  11px                hints, table headers, badges, axis ticks
 *   (hero numbers in the detail header are display type, not a body tier)
 */
export const T_TITLE = 'text-xs font-semibold uppercase tracking-wide text-zinc-400';
export const T_LABEL = 'text-[13px] font-medium text-zinc-200';
export const T_BODY = 'text-[13px] font-medium text-zinc-300 leading-relaxed';
export const T_VALUE = 'font-mono tabular-nums text-[13px] font-medium text-white';
export const T_CAPTION = 'text-[11px] text-zinc-500';

/** Block surface: same border, radius and fill for every block. */
export const BLOCK = 'rounded-xl border border-white/[0.07] bg-white/[0.02]';
export const BLOCK_PAD = 'p-3';

/** Semantic accents (besides team colour and probability bars). */
export const WARN_BADGE = 'rounded border border-amber-500/40 bg-amber-500/10 text-amber-300';
export const INFO_BADGE = 'rounded border border-sky-400/30 bg-sky-500/[0.08] text-sky-200';
