/**
 * Type scale, surface and colour-role tokens shared across the app.
 * Tailwind class strings only. Do not add ad-hoc text sizes, weights or
 * greys in components; pick a tier from here. Sizes come from the
 * `fontSize` tokens in tailwind.config.js (caption 11, title 12, body 13,
 * heading 14). Nothing renders below 11px.
 *
 *   DISPLAY  page title, hero numbers   bold (the only bold), set size inline (text-2xl and up)
 *   HEADING  14px semibold, normal case panel titles
 *   T_TITLE  12px semibold caps, tracking-wide  section titles, table headers
 *   T_LABEL  13px medium                row labels
 *   T_BODY   13px medium                running text
 *   T_VALUE  13px mono tabular          numbers and timings (mono is for numbers only)
 *   T_CAPTION 11px                      hints, badges, axis ticks
 *
 * Weights: medium and semibold only; bold only in DISPLAY. Wide tracking
 * only on T_TITLE and the page title. Text greys: white, zinc-200/300/400/500.
 *
 * Borders: 3 levels, white/[0.07] default, [0.12] hover, [0.2] selected/focus.
 * Fills: 3 levels, white/[0.02] block, [0.04] control, [0.08] hover.
 */
export const DISPLAY = 'font-bold leading-none text-white';
export const HEADING = 'text-heading font-semibold text-white';
export const T_TITLE = 'text-title font-semibold uppercase tracking-wide text-zinc-400';
export const T_LABEL = 'text-body font-medium text-zinc-200';
export const T_BODY = 'text-body font-medium text-zinc-300 leading-relaxed';
export const T_VALUE = 'font-mono tabular-nums text-body font-medium text-white';
export const T_CAPTION = 'text-caption text-zinc-400';

/** Icon sizes (lucide `size` prop): inline with text, controls, status tiles. */
export const ICON = { sm: 12, md: 14, lg: 20 } as const;

/** Livery colour used before any driver is selected. Mirrors f1.red. */
export const LIVERY_DEFAULT = '#E10600';

/** Block surface: same border, radius and fill for every block. */
export const BLOCK = 'rounded-xl border border-white/[0.07] bg-white/[0.02]';
export const BLOCK_PAD = 'p-3';

/** Semantic accents (besides team colour and probability bars). */
export const WARN_BADGE = 'rounded border border-amber-500/40 bg-amber-500/10 text-amber-300';
export const INFO_BADGE = 'rounded border border-sky-400/30 bg-sky-500/[0.08] text-sky-200';
/** Error: red-300 text on red-500/10 fill, red-500/30 border. */
export const ERROR_BOX = 'rounded-xl border border-red-500/30 bg-red-500/10 text-red-300';
