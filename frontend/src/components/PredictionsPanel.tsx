import React, {
  memo,
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type CSSProperties,
} from 'react';
import { createPortal } from 'react-dom';
import { RacePrediction, DriverPrediction, Session, EngineTrace } from '../types/f1';
import { fetchRacePrediction, fetchSessions } from '../services/api';
import { PredictionPipeline } from './PredictionPipeline';
import { ModelInputs } from './ModelInputs';
import { cleanHeadshotUrl, formatDriverName, formatGap } from '../utils/driver';
import {
  TrendingUp,
  Trophy,
  CloudRain,
  Sun,
  Thermometer,
  X,
  Cpu,
  Gauge,
  History,
  Flag,
  AlertTriangle,
  MousePointerClick,
  Scale,
  BarChart3,
  ChevronDown,
  type LucideIcon,
} from 'lucide-react';

/* ------------------------------------------------------------------ */
/* Formatting helpers                                                  */
/* ------------------------------------------------------------------ */

function pct(value: number, digits?: number): string {
  if (value === 0) {
    return `${(value * 100).toFixed(digits ?? 1)}%`;
  }
  // Tiny but non-zero probabilities must never display as a misleading 0.0%
  if (value < 0.0005) {
    return '<0.1%';
  }
  if (value < 0.1) {
    return `${(value * 100).toFixed(digits ?? 1)}%`;
  }
  return `${Math.round(value * 100)}%`;
}

function deltaSeconds(value?: number): string {
  return value === undefined ? '—' : formatGap(value);
}

/* ------------------------------------------------------------------ */
/* Hover knowledge base — what each metric means and how it is built   */
/* ------------------------------------------------------------------ */

interface Hint {
  title: string;
  body: string;
}

const HINTS: Record<string, Hint> = {
  predictedPosition: {
    title: 'Expected finish',
    body: 'The big P number is this driver’s rank among all of the model’s predictions for the field. Behind it sits a continuous pace score that blends qualifying pace (40%), practice pace (20%), long-run pace (15%), track history (15%) and recent form (10%) — a raw score of 7.8 means “expected around P7–P8”. The score is shown underneath the rank. In a wet race the weights shift towards recent form, because driver skill beats car performance in the rain.',
  },
  winChance: {
    title: 'Win probability',
    body: 'Share of 4,000 Monte-Carlo race simulations this driver wins. Each run resamples every driver’s finish around the expected order (σ ≈ 1.4 positions in the dry, σ ≈ 2.2 in the wet), then multiplies the noise with a per-race chaos factor between 0.4 (processional) and 2.4 (safety cars, first-lap incidents, strategy luck) — so a strong midfield car can absolutely win a chaotic race. Per-driver DNF risk from this season’s reliability is rolled on top.',
  },
  podiumChance: {
    title: 'Podium probability',
    body: 'Share of 4,000 Monte-Carlo simulations in which this driver finishes on the top-3 step. Sensitive to pace AND to retirements ahead — a reliable car on P5 pace beats a fragile car on P3 pace.',
  },
  pointsChance: {
    title: 'Points probability',
    body: 'Share of 4,000 Monte-Carlo simulations in which this driver finishes inside the top 10 and scores. Mostly a sanity metric: only a genuinely bad weekend pushes this below ~90%.',
  },
  expectedPoints: {
    title: 'Expected points (Ø)',
    body: 'Average championship points collected across all simulation runs, scored on the official table (25-18-15-12-10-8-6-4-2-1). This is what a bet on this result would pay on average.',
  },
  grid: {
    title: 'Grid position',
    body: 'Official qualifying classification. When no classification exists, it falls back to the fastest-lap ranking of the qualifying session. Worth up to ~40% of the pace index — starting order matters.',
  },
  qualiDelta: {
    title: 'Qualifying delta',
    body: 'Gap in seconds to the fastest qualifying lap of the weekend. Pure single-lap pace at this exact track: lights-out performance with no fuel saving, no traffic.',
  },
  fpDelta: {
    title: 'Practice delta (FP1–FP3)',
    body: 'Best clean lap across all three free practice sessions, measured against the fastest of those sessions. Captures pace set outside qualifying pressure — including set-up work by the engineers.',
  },
  longRunDelta: {
    title: 'Long-run pace (practice)',
    body: 'Median lap time of race-simulation running in practice: only laps from lap 3 onward, outliers beyond 110% of the driver’s own best lap removed. The closest available proxy for true race pace — tyre wear included.',
  },
  trackHistory: {
    title: 'Track history',
    body: 'Average finishing position at this exact circuit over the last up-to-three seasons. Captures track-specific traits: car concept, driver feel, even local knowledge. Weight 15%.',
  },
  recentForm: {
    title: 'Recent form',
    body: 'Average finishing position over the last three Grands Prix of this season. Momentum and upgrades live here. Weight 10% in the dry — but 35% in wet conditions, where driver skill dominates.',
  },
  dnfRisk: {
    title: 'DNF risk',
    body: 'Probability this driver retires before the flag. Base rate: this season’s own DNF share shrunk towards the 8% fleet average (a single retirement over three races must not mean 33%). Capped at 35%',
  },
  weather: {
    title: 'Weekend conditions',
    body: 'Aggregated from OpenF1 weather telemetry from the practice sessions and Grand Prix qualifying only (the race itself is never used, it would be future information). A rain flag modifies the model: weights shift towards recent form and every simulation gets noisier (σ 1.4 → 2.2).',
  },
  engine: {
    title: 'Prediction engine',
    body: 'With a trained XGBoost artifact, the model predicts expected positions and is blended 70/30 with the transparent baseline. Without an artifact (or with brand-new cars) the baseline carries the full prediction. Monte-Carlo always runs 4,000 laps of the dice.',
  },
  scoreComposition: {
    title: 'Score composition',
    body: 'How the raw pace score was assembled: every feature is ranked against the other drivers (0 = fastest, 1 = slowest), weighted, and summed relative to a mid-field baseline of 0.5. Green bars moved this driver forward, red bars held them back. A missing feature hands its weight over to the remaining ones — nothing is silently dropped.',
  },
  finishDistribution: {
    title: 'Simulated finish distribution',
    body: 'Where this driver ended up across all 4,000 Monte-Carlo races: bar height = share of simulations finishing at exactly that position. The ranges underneath cover 50% (P25–P75) and 80% (P10–P90) of simulated classified results — the realistic band around the expected rank, chaos and DNFs included.',
  },
  engineRoom: {
    title: 'Engine room',
    body: 'The exact configuration behind this prediction: which engine produced the expected positions, how learned and baseline estimates were blended, the active feature weights (they shift in the wet), the noise sigma, the per-race chaos range, the DNF shrinkage and the deterministic simulation seed — same seed, same result.',
  },
};

/**
 * Liquid-glass knowledge chip: hovering reveals a floating blurred info
 * card (no native tooltips) explaining what the value is, where it comes
 * from and how it feeds the model.
 *
 * The card renders through a portal into document.body and is positioned
 * with fixed coordinates, clamped to the viewport — the same approach the
 * CircuitMap driver card uses — so it can never be clipped by a scroll
 * container or hang off-screen.
 */
const UNPLACED_STYLE: CSSProperties = {
  position: 'fixed',
  left: 0,
  top: 0,
  visibility: 'hidden',
};

function GlassInfo({
  hintKey,
  extra,
  block = false,
  children,
}: {
  hintKey: keyof typeof HINTS;
  /** Optional exact value line (e.g. the unrounded average) shown on hover */
  extra?: string;
  /** Render as a full-width block instead of an inline span — REQUIRED for
   *  stacked tiles: inline spans flow side-by-side like words and wrap */
  block?: boolean;
  children: React.ReactNode;
}) {
  const anchorRef = useRef<HTMLSpanElement>(null);
  const cardRef = useRef<HTMLDivElement>(null);
  const [open, setOpen] = useState(false);
  // Until the card has been measured and placed it stays invisible at a fixed
  // origin — otherwise it flashes unpositioned (page-left) on first open.
  const [style, setStyle] = useState<CSSProperties>(UNPLACED_STYLE);

  const place = useCallback(() => {
    const anchor = anchorRef.current;
    const card = cardRef.current;
    if (!anchor || !card) return;
    const rect = anchor.getBoundingClientRect();
    const width = card.offsetWidth;
    const height = card.offsetHeight;
    const vw = window.innerWidth;
    const vh = window.innerHeight;

    // Horizontally centred on the trigger, clamped to the viewport
    let left = rect.left + rect.width / 2 - width / 2;
    left = Math.min(Math.max(left, 12), Math.max(12, vw - width - 12));

    // Prefer below the trigger; flip above when the space runs out
    let top = rect.bottom + 10;
    if (top + height > vh - 12) {
      top = rect.top - height - 10;
    }
    if (top < 12) top = 12;

    setStyle({ position: 'fixed', left: Math.round(left), top: Math.round(top) });
  }, []);

  // Layout effect: measure and place before the browser paints the card
  useLayoutEffect(() => {
    if (!open) {
      setStyle(UNPLACED_STYLE);
      return;
    }
    place();
    window.addEventListener('resize', place);
    window.addEventListener('scroll', place, true);
    return () => {
      window.removeEventListener('resize', place);
      window.removeEventListener('scroll', place, true);
    };
  }, [open, place]);

  const hint = HINTS[hintKey];
  return (
    <span
      ref={anchorRef}
      className={block ? 'relative block w-full' : 'relative inline-flex'}
      onMouseEnter={() => setOpen(true)}
      onMouseLeave={() => setOpen(false)}
    >
      {children}
      {open &&
        createPortal(
          <div ref={cardRef} className="pointer-events-none z-[100]" style={style}>
            <div
              className="relative w-80 rounded-2xl overflow-hidden p-4"
              style={{
                background:
                  'linear-gradient(135deg, rgba(255,255,255,0.14) 0%, rgba(255,255,255,0.05) 100%)',
                backdropFilter: 'blur(20px) saturate(180%)',
                WebkitBackdropFilter: 'blur(20px) saturate(180%)',
                border: '1px solid rgba(255,255,255,0.22)',
                boxShadow:
                  '0 8px 32px rgba(0,0,0,0.55), inset 0 1px 0 rgba(255,255,255,0.18), 0 0 0 1px rgba(0,0,0,0.12)',
              }}
            >
              {/* Specular highlight streak */}
              <div
                className="pointer-events-none absolute top-0 left-3 right-3 h-px"
                style={{
                  background:
                    'linear-gradient(90deg, transparent, rgba(255,255,255,0.5), transparent)',
                }}
              />
              <div className="text-[13px] font-extrabold tracking-wide text-white uppercase">
                {hint.title}
              </div>
              <div className="mt-1.5 text-[13px] leading-relaxed text-zinc-200">{hint.body}</div>
              {extra && (
                <div className="mt-2 pt-2 border-t border-white/[0.12] text-xs font-mono font-medium text-white/90">
                  {extra}
                </div>
              )}
            </div>
          </div>,
          document.body,
        )}
    </span>
  );
}

/* ------------------------------------------------------------------ */
/* Probability bar (larger variant for the detail panel)               */
/* ------------------------------------------------------------------ */

function ProbBar({
  label,
  value,
  color,
  hintKey,
  large = false,
}: {
  label: string;
  value: number;
  color: string;
  hintKey?: keyof typeof HINTS;
  large?: boolean;
}) {
  const bar = (
    <div className="flex items-center gap-3 min-w-0 w-full">
      <span
        className={`shrink-0 font-medium text-zinc-400 uppercase tracking-wider ${
          large ? 'w-24 text-[13px]' : 'w-12 text-[10px]'
        }`}
      >
        {label}
      </span>
      {/* Value sits directly after the label — never drifts to the far
          right where it could visually merge with the next row's label */}
      <span
        className={`shrink-0 font-mono font-medium text-white ${large ? 'w-16 text-lg' : 'w-10 text-[10px]'}`}
      >
        {pct(value, large ? 1 : undefined)}
      </span>
      <div
        className={`flex-1 rounded-full bg-white/[0.06] overflow-hidden ${
          large ? 'h-3' : 'h-1.5'
        }`}
      >
        <div
          className="h-full rounded-full transition-all duration-700"
          style={{ width: `${Math.max(value * 100, value > 0 ? 1.5 : 0)}%`, backgroundColor: color }}
        />
      </div>
    </div>
  );
  return hintKey ? (
    <GlassInfo hintKey={hintKey} block={large}>
      {bar}
    </GlassInfo>
  ) : (
    bar
  );
}

/* ------------------------------------------------------------------ */
/* Team logo monogram + headshot                                        */
/* ------------------------------------------------------------------ */

function DriverAvatar({
  driver,
  size = 'md',
}: {
  driver: DriverPrediction;
  size?: 'sm' | 'md' | 'lg';
}) {
  const headshotUrl = cleanHeadshotUrl(driver.headshot_url, driver.driver_number);
  const dims = size === 'lg' ? 'h-14 w-14' : size === 'md' ? 'h-10 w-10' : 'h-8 w-8';
  return (
    <div
      className={`relative ${dims} shrink-0 rounded-full overflow-hidden border border-white/[0.12]`}
      style={{ backgroundColor: `${driver.team_colour}26` }}
    >
      {headshotUrl ? (
        <img
          src={headshotUrl}
          alt={driver.name_acronym}
          className="h-full w-full object-cover object-top bg-black/30 scale-[1.3] origin-top"
          onError={(e) => {
            (e.target as HTMLImageElement).style.display = 'none';
          }}
        />
      ) : null}
      {!headshotUrl && (
        <div className="absolute inset-0 flex items-center justify-center font-bold text-white">
          {driver.name_acronym}
        </div>
      )}
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Podium: P2 left, P1 raised in the middle, P3 right                  */
/* ------------------------------------------------------------------ */

const PodiumStep: React.FC<{
  driver: DriverPrediction;
  place: number;
  height: string;
  onSelect(): void;
  featured?: boolean;
  isSelected?: boolean;
}> = memo(function PodiumStep({ driver, place, height, onSelect, featured, isSelected }) {
  const color = driver.team_colour;
  const rankColor =
    place === 1 ? 'text-yellow-400' : place === 2 ? 'text-zinc-300' : 'text-amber-600';
  // Small, crisp headshot: far below its native resolution, so it can
  // never look pixelated. Same portrait ratio on every step — a small square
  // box at full zoom crops the head hard and reads as "cut off".
  const photoWrap = featured ? 'h-[6.5rem] w-24' : 'h-24 w-20';
  const photoZoom = featured ? 'scale-[1.3]' : 'scale-[1.15]';

  return (
    <button
      onClick={onSelect}
      aria-pressed={isSelected}
      className="group relative flex flex-col items-stretch w-full rounded-2xl border overflow-hidden transition-[transform,box-shadow,border-color] duration-200 hover:scale-[1.02] focus:outline-none"
      style={{
        height,
        // Persistent compositing layer: without it the hover scale promotes
        // the layer on hover/click, which re-groups the mix-blend-screen
        // cursor glow above it and flashes the card white for one frame
        willChange: 'transform',
        borderColor: isSelected
          ? 'rgba(255,255,255,0.45)'
          : featured
          ? `${color}aa`
          : 'rgba(255,255,255,0.1)',
        background: `linear-gradient(180deg, ${color}${isSelected ? '3d' : '26'} 0%, ${
          color
        }10 45%, rgba(0,0,0,0.45) 100%)`,
        boxShadow: isSelected
          ? `0 0 0 2px ${color}, 0 0 26px ${color}59`
          : featured
          ? `0 0 34px ${color}38`
          : undefined,
      }}
    >
      {/* Selection tag — obvious but small */}
      {isSelected && (
        <span className="absolute top-2 right-2 z-10 rounded-full border border-white/[0.35] bg-black/50 px-1.5 py-px text-[8px] font-mono font-bold tracking-widest text-white">
          SELECTED
        </span>
      )}
      {/* Photo + name section: content distributed over the full card width */}
      <div className="relative flex-1 min-h-0 flex flex-col items-center justify-center gap-2 pt-3 px-2">
        {/* Soft team-colour halo behind the headshot */}
        <div
          className="pointer-events-none absolute inset-x-0 top-0 h-full"
          style={{ background: `radial-gradient(ellipse at 50% 15%, ${color}30 0%, transparent 60%)` }}
        />
        <div
          className={`relative shrink-0 overflow-hidden rounded-xl border border-white/[0.14] ${photoWrap}`}
          style={{ boxShadow: `0 0 0 1px ${color}40, 0 4px 14px rgba(0,0,0,0.45)` }}
        >
          {cleanHeadshotUrl(driver.headshot_url, driver.driver_number) ? (
            <img
              src={cleanHeadshotUrl(driver.headshot_url, driver.driver_number)}
              alt={driver.name_acronym}
              className={`absolute inset-0 h-full w-full object-cover object-top bg-black/30 origin-top ${photoZoom}`}
              onError={(e) => {
                (e.target as HTMLImageElement).style.display = 'none';
              }}
            />
          ) : null}
          {!cleanHeadshotUrl(driver.headshot_url, driver.driver_number) && (
            <div className="absolute inset-0 flex items-center justify-center text-lg font-bold text-white/90">
              {driver.name_acronym}
            </div>
          )}
        </div>
        {/* Name plate under the photo */}
        <div className="relative text-center max-w-full">
          <div
            className={`tracking-wide text-white leading-tight ${featured ? 'text-base' : 'text-sm'}`}
            style={{ fontFamily: 'Formula1-Display-Bold, Formula1-Bold, sans-serif' }}
          >
            {driver.name_acronym}
          </div>
          <div className="text-[11px] font-medium text-zinc-400 truncate leading-tight">
            {driver.team_name}
          </div>
        </div>
      </div>

      {/* Plinth: place number clearly separated from the win probability */}
      <div
        className="flex items-center justify-between gap-2 px-3.5 py-2 border-t shrink-0"
        style={{ borderColor: `${color}55`, backgroundColor: `${color}16` }}
      >
        <span className={`font-mono font-black ${featured ? 'text-2xl' : 'text-lg'} ${rankColor} leading-none`}>
          {place}
        </span>
        <GlassInfo hintKey="winChance">
          <span className="flex flex-col items-end cursor-help leading-none">
            <span className="text-[10px] font-medium text-zinc-400 uppercase tracking-wide">Win</span>
            <span
              className={`font-mono font-bold ${featured ? 'text-base' : 'text-sm'}`}
              style={{ color }}
            >
              {pct(driver.p_win)}
            </span>
          </span>
        </GlassInfo>
      </div>
    </button>
  );
});

/* ------------------------------------------------------------------ */
/* Full-height driver detail panel                                     */
/* ------------------------------------------------------------------ */

function FeatureRow({
  icon: Icon,
  label,
  value,
  hintKey,
  extra,
}: {
  icon: LucideIcon;
  label: string;
  value: string;
  hintKey: keyof typeof HINTS;
  extra?: string;
}) {
  return (
    <GlassInfo hintKey={hintKey} extra={extra} block>
      <div className="flex w-full cursor-help items-center gap-4 rounded-xl border border-white/[0.07] bg-white/[0.03] px-4 py-3.5 transition-colors hover:border-white/[0.18] hover:bg-white/[0.06]">
        <Icon size={20} className="shrink-0 text-zinc-400" />
        <span className="w-36 shrink-0 text-[13px] font-medium text-zinc-200 uppercase tracking-wide">
          {label}
        </span>
        <span className="ml-auto font-mono text-lg font-medium text-white">{value}</span>
      </div>
    </GlassInfo>
  );
}

/* ------------------------------------------------------------------ */
/* Engine Room: score composition waterfall                            */
/* ------------------------------------------------------------------ */

function SectionHeader({
  icon: Icon,
  hintKey,
  children,
}: {
  icon: LucideIcon;
  hintKey: keyof typeof HINTS;
  children: React.ReactNode;
}) {
  return (
    <div className="text-xs font-semibold text-zinc-400 uppercase tracking-wide flex items-center gap-1.5">
      <Icon size={13} />
      <GlassInfo hintKey={hintKey}>
        <span className="cursor-help underline decoration-dotted decoration-white/30 underline-offset-2">
          {children}
        </span>
      </GlassInfo>
    </div>
  );
}

function ScoreComposition({ driver, color }: { driver: DriverPrediction; color: string }) {
  const exp = driver.explanation;
  if (!exp || !exp.score_composition.length) return null;
  const maxAbs = Math.max(
    ...exp.score_composition.map((c) => Math.abs(c.contribution ?? 0)),
    0.001,
  );

  return (
    <div className="space-y-2">
      <SectionHeader icon={Scale} hintKey="scoreComposition">
        Score composition — how the pace index was built
      </SectionHeader>
      <div className="space-y-1.5">
        {exp.score_composition.map((c) => (
          <div
            key={c.feature}
            className={`flex items-center gap-3 rounded-lg border border-white/[0.06] bg-white/[0.02] px-3 py-2.5 ${
              c.available ? '' : 'opacity-50'
            }`}
          >
            <span className="w-40 shrink-0 text-[13px] font-medium text-zinc-200 truncate">
              {c.label}
            </span>
            <span className="shrink-0 text-xs font-mono text-zinc-500">
              ×{c.weight.toFixed(2)}
            </span>
            {c.available ? (
              <>
                {/* Diverging bar: contributions push away from the midfield line */}
                <div className="relative h-2.5 flex-1 rounded-full bg-white/[0.05] overflow-hidden">
                  <div className="absolute top-0 bottom-0 left-1/2 w-px bg-white/20" />
                  <div
                    className="absolute top-0 bottom-0 rounded-full"
                    style={{
                      backgroundColor: (c.contribution ?? 0) >= 0 ? '#34d399' : '#f87171',
                      left:
                        (c.contribution ?? 0) >= 0
                          ? '50%'
                          : `${50 - (Math.abs(c.contribution ?? 0) / maxAbs) * 50}%`,
                      width: `${(Math.abs(c.contribution ?? 0) / maxAbs) * 50}%`,
                    }}
                  />
                </div>
                <span
                  className={`shrink-0 w-14 text-right text-sm font-mono font-medium ${
                    (c.contribution ?? 0) >= 0.02
                      ? 'text-emerald-300'
                      : (c.contribution ?? 0) <= -0.02
                      ? 'text-red-300'
                      : 'text-zinc-400'
                  }`}
                >
                  {(c.contribution ?? 0) >= 0 ? '+' : ''}
                  {(c.contribution ?? 0).toFixed(3)}
                </span>
              </>
            ) : (
              <>
                <div className="flex-1 flex items-center">
                  <span className="text-xs font-medium text-zinc-500">
                    no data · weight redistributed
                  </span>
                </div>
                <span className="shrink-0 w-14 text-right text-sm font-mono text-zinc-600">—</span>
              </>
            )}
          </div>
        ))}
      </div>
      <div className="rounded-lg border border-white/[0.06] bg-white/[0.02] px-3 py-2.5 text-[13px] font-medium text-zinc-300 leading-relaxed">
        Pace index{' '}
        <span className="font-mono font-bold text-white">{exp.score?.toFixed(3)}</span> → baseline
        expects{' '}
        <span className="font-mono font-bold text-white">P{exp.raw_baseline_position?.toFixed(1)}</span>
        {exp.basis === 'blend' && exp.ml_position != null && (
          <>
            {' '}· blended 30/70 with XGBoost{' '}
            <span className="font-mono font-bold text-white">P{exp.ml_position.toFixed(1)}</span> →{' '}
            <span className="font-mono font-bold" style={{ color }}>
              P{driver.predicted_position.toFixed(1)}
            </span>
          </>
        )}
      </div>
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Engine Room: simulated finish-position distribution                 */
/* ------------------------------------------------------------------ */

function FinishDistribution({ driver, color }: { driver: DriverPrediction; color: string }) {
  const sim = driver.explanation?.sim;
  if (!sim || !sim.histogram?.length) return null;
  const maxP = Math.max(...sim.histogram, 0.02);
  const q = sim.percentiles;
  // Axis ticks adapt to the field size N: P1, every 5th, and P(N) when not crowded
  const n = sim.histogram.length;
  const ticks = new Set<number>([0]);
  for (let pos = 5; pos <= n; pos += 5) ticks.add(pos - 1);
  if (n - 1 - Math.max(...ticks) >= 3) ticks.add(n - 1);

  return (
    <div className="space-y-2">
      <SectionHeader icon={BarChart3} hintKey="finishDistribution">
        Simulated finish distribution (4,000 races)
      </SectionHeader>
      <div className="rounded-xl border border-white/[0.07] bg-white/[0.02] p-3">
        {/* One bar per classified position P1..PN (N = field size); height = share of sims */}
        <div className="flex items-end gap-[3px] h-20">
          {sim.histogram.map((p, i) => (
            <div key={i} className="flex-1 h-full flex flex-col justify-end">
              {p > 0 && (
                <div
                  className="w-full rounded-t-sm transition-all"
                  style={{
                    height: `${(p / maxP) * 100}%`,
                    backgroundColor: color,
                    opacity: 0.35 + 0.65 * (p / maxP),
                    minHeight: 2,
                  }}
                />
              )}
            </div>
          ))}
        </div>
        <div className="mt-1.5 flex gap-[3px]">
          {sim.histogram.map((_, i) => (
            <div key={i} className="flex-1 min-w-0 whitespace-nowrap text-center text-[10px] font-mono font-medium text-zinc-500">
              {ticks.has(i) ? `P${i + 1}` : ''}
            </div>
          ))}
        </div>
        <div className="mt-2 pt-2 border-t border-white/[0.08] text-[13px] font-medium text-zinc-300 leading-relaxed">
          {q.p25 != null && q.p75 != null && (
            <span>
              50% of sims: <span className="font-mono font-bold text-white">P{q.p25.toFixed(0)}–P{q.p75.toFixed(0)}</span>
            </span>
          )}
          {q.p10 != null && q.p90 != null && (
            <span>
              {' '}· 80%: <span className="font-mono font-bold text-white">P{q.p10.toFixed(0)}–P{q.p90.toFixed(0)}</span>
            </span>
          )}
          <span> · DNF <span className="font-mono font-bold text-white">{pct(sim.p_dnf, 1)}</span></span>
        </div>
      </div>
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Engine Room: collapsible engine configuration trace                 */
/* ------------------------------------------------------------------ */

const WEIGHT_LABELS: Record<string, string> = {
  quali_delta: 'Qualifying pace',
  practice_delta: 'Practice pace',
  long_run_delta: 'Long-run pace',
  track_avg_finish: 'Track history',
  form_avg_finish: 'Recent form',
};

function EngineRoom({ engine }: { engine?: EngineTrace | null }) {
  const [open, setOpen] = useState(false);
  if (!engine) return null;
  const maxWeight = Math.max(...Object.values(engine.weights), 0.001);

  const rows: [string, React.ReactNode][] = [
    ['Engine', engine.model_source],
    [
      'Blend',
      engine.ml_used && engine.blend
        ? `XGBoost ${Math.round(engine.blend.ml * 100)}% + baseline ${Math.round(engine.blend.baseline * 100)}%`
        : 'baseline only',
    ],
    ['Mode', engine.mode === 'rain' ? 'wet — rain weights active' : 'dry'],
    ['Noise σ', `±${engine.sigma.toFixed(1)} positions`],
    ['Chaos', `${engine.chaos.min.toFixed(1)} – ${engine.chaos.max.toFixed(1)} × σ per race`],
    ['Monte-Carlo', `${engine.mc_runs.toLocaleString()} runs · seed ${engine.seed}`],
    ['DNF model', `base ${pct(engine.dnf_base_rate, 0)} · shrink prior weight ${engine.dnf_shrink_prior}`],
  ];

  return (
    <div className="rounded-xl border border-white/[0.06] bg-white/[0.02] overflow-hidden">
      <GlassInfo hintKey="engineRoom" block>
        <button
          onClick={() => setOpen(!open)}
          className="w-full flex items-center gap-2 px-3 py-3 text-xs font-semibold text-zinc-300 uppercase tracking-wide transition-colors hover:bg-white/[0.04]"
        >
          <Cpu size={14} className="text-zinc-500" />
          Engine room — exact configuration
          <ChevronDown
            size={14}
            className={`ml-auto transition-transform duration-200 ${open ? 'rotate-180' : ''}`}
          />
        </button>
      </GlassInfo>
      {open && (
        <div className="px-3 pb-3 space-y-2">
          {rows.map(([key, value]) => (
            <div key={key} className="flex items-baseline justify-between gap-3">
              <span className="shrink-0 text-xs font-medium text-zinc-400">{key}</span>
              <span className="text-right text-xs font-medium text-zinc-200">{value}</span>
            </div>
          ))}
          <div className="pt-1 space-y-1.5">
            <div className="text-xs font-semibold text-zinc-400 uppercase tracking-wide">
              Active feature weights ({engine.mode})
            </div>
            {Object.entries(engine.weights).map(([feature, weight]) => (
              <div key={feature} className="flex items-center gap-2">
                <span className="w-32 shrink-0 text-xs font-medium text-zinc-400 truncate">
                  {WEIGHT_LABELS[feature] ?? feature}
                </span>
                <div className="flex-1 h-2 rounded-full bg-white/[0.05] overflow-hidden">
                  <div
                    className="h-full rounded-full bg-red-500/70"
                    style={{ width: `${(weight / maxWeight) * 100}%` }}
                  />
                </div>
                <span className="shrink-0 w-10 text-right text-xs font-mono font-medium text-zinc-200">
                  {weight.toFixed(2)}
                </span>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

const DriverDetail: React.FC<{
  driver: DriverPrediction;
  rank: number;
  engine?: EngineTrace;
  onClose: () => void;
}> = memo(function DriverDetail({ driver, rank, engine, onClose }) {
    const color = driver.team_colour;
    const fullName = formatDriverName(driver.full_name, driver.name_acronym);
    // Scroll reset on driver switch. The panel itself is NOT remounted on a
    // driver change (no key remount upstream) so the probability bars can
    // animate smoothly between drivers instead of snapping to their end value.
    const bodyRef = useRef<HTMLDivElement | null>(null);
    useEffect(() => {
      bodyRef.current?.scrollTo({ top: 0 });
    }, [driver.driver_number]);

    return (
      <div className="flex flex-col flex-1 min-h-0 overflow-hidden rounded-2xl border border-white/[0.1] bg-gradient-to-b from-white/[0.04] to-black/60 shadow-[0_16px_40px_rgba(0,0,0,0.5)] backdrop-blur-2xl">
        {/* Header with team-colour wash */}
        <div
          className="relative shrink-0 px-4 pt-4 pb-3 border-b border-white/[0.08]"
          style={{ background: `linear-gradient(135deg, ${color}26 0%, transparent 70%)` }}
        >
          <button
            onClick={onClose}
            className="absolute right-3 top-3 flex h-7 w-7 items-center justify-center rounded-lg text-zinc-400 transition-colors hover:bg-white/[0.08] hover:text-white"
            aria-label="Close driver detail"
          >
            <X size={15} />
          </button>

          <div className="flex items-center gap-3 pr-8">
            <DriverAvatar driver={driver} size="lg" />
            <div className="min-w-0">
              <div className="flex items-center gap-2">
                <span
                  className="text-2xl tracking-wide text-white leading-none"
                  style={{ fontFamily: 'Formula1-Display-Bold, Formula1-Bold, sans-serif' }}
                >
                  {driver.name_acronym}
                </span>
              </div>
              <div className="mt-0.5 text-xs font-medium text-zinc-200 truncate">{fullName}</div>
              <div className="text-xs font-medium text-zinc-500 truncate">{driver.team_name}</div>
            </div>
          </div>
        </div>

        {/* Body */}
        <div ref={bodyRef} className="flex-1 overflow-y-auto custom-scrollbar p-4 space-y-5">
          {/* Hero numbers: the driver's PREDICTED RANK (matches the leaderboard)
              + the raw continuous model score as context */}
          <div className="flex items-end justify-between gap-3">
            <GlassInfo hintKey="predictedPosition">
              <div className="cursor-help">
                <div className="text-5xl font-black leading-none text-white">P{rank}</div>
                <div className="mt-1 text-xs font-medium text-zinc-400 uppercase tracking-wide">
                  Expected finish · raw score{' '}
                  <span className="font-mono">{driver.predicted_position.toFixed(1)}</span>
                </div>
              </div>
            </GlassInfo>
            <GlassInfo hintKey="winChance">
              <div className="cursor-help text-right">
                <div className="text-3xl font-black leading-none" style={{ color }}>
                  {pct(driver.p_win)}
                </div>
                <div className="mt-1 text-xs font-medium text-zinc-400 uppercase tracking-wide">
                  Win chance
                </div>
              </div>
            </GlassInfo>
          </div>

          {/* Probabilities */}
          <div className="space-y-3 rounded-xl border border-white/[0.07] bg-white/[0.02] p-4">
            <ProbBar label="WIN" value={driver.p_win} color={color} hintKey="winChance" large />
            <ProbBar label="PODIUM" value={driver.p_podium} color="#f59e0b" hintKey="podiumChance" large />
            <ProbBar label="POINTS" value={driver.p_points} color="#10b981" hintKey="pointsChance" large />
          </div>

          {/* Feature breakdown — one roomy tile per feature, top to bottom */}
          <div className="space-y-2">
            <div className="text-xs font-semibold text-zinc-400 uppercase tracking-wide flex items-center gap-1.5">
              <MousePointerClick size={13} />
              Feature breakdown — hover for details
            </div>
            <FeatureRow icon={Flag} label="Grid" hintKey="grid"
              value={driver.grid_position ? `P${driver.grid_position}` : '—'} />
            <FeatureRow icon={Cpu} label="Quali Δ" hintKey="qualiDelta"
              value={deltaSeconds(driver.quali_delta)}
              extra={
                driver.data_quality?.quali_laps
                  ? `Based on ${driver.data_quality.quali_laps} timed qualifying laps.`
                  : undefined
              } />
            <FeatureRow icon={Cpu} label="Practice Δ" hintKey="fpDelta"
              value={deltaSeconds(driver.practice_delta)}
              extra={
                driver.data_quality?.practice_laps
                  ? `Based on ${driver.data_quality.practice_laps} timed laps across FP1–FP3.`
                  : undefined
              } />
            <FeatureRow icon={Gauge} label="Long-run Δ" hintKey="longRunDelta"
              value={deltaSeconds(driver.long_run_delta)}
              extra={
                driver.data_quality?.longrun_laps
                  ? `Median of ${driver.data_quality.longrun_laps} race-simulation laps (lap 3+, outliers removed).`
                  : undefined
              } />
            <FeatureRow icon={History} label="Track" hintKey="trackHistory"
              value={
                driver.track_races
                  ? `Ø P${Math.round(driver.track_avg_finish ?? 0)} · best P${driver.track_best} · ${driver.track_races} ${driver.track_races === 1 ? 'race' : 'races'}`
                  : 'no data'
              }
              extra={
                driver.track_races
                  ? `Exact average: P${(driver.track_avg_finish ?? 0).toFixed(1)} over ${driver.track_races} race${driver.track_races === 1 ? '' : 's'} at this circuit.`
                  : undefined
              } />
            <FeatureRow icon={TrendingUp} label="Form" hintKey="recentForm"
              value={driver.form_avg_finish ? `Ø P${Math.round(driver.form_avg_finish)}` : 'no data'}
              extra={
                driver.form_avg_finish
                  ? `Exact average: P${driver.form_avg_finish.toFixed(1)} over the last 3 Grands Prix.`
                  : undefined
              } />
            <FeatureRow icon={AlertTriangle} label="DNF risk" hintKey="dnfRisk"
              value={driver.dnf_risk !== undefined ? pct(driver.dnf_risk, 1) : '—'}
              extra={
                driver.explanation
                  ? `Raw ${
                      driver.explanation.dnf.raw_rate != null
                        ? pct(driver.explanation.dnf.raw_rate, 1)
                        : 'no data'
                    } over ${driver.explanation.dnf.races ?? 0} races, shrunk towards the fleet average → ${pct(
                      driver.explanation.dnf.smoothed,
                      1,
                    )}${driver.explanation.dnf.clamped ? ' (clamped to band)' : ''}.`
                  : undefined
              } />
          </div>

          {/* Engine Room: contribution waterfall */}
          <ScoreComposition driver={driver} color={color} />

          {/* Engine Room: simulated finish-position fan */}
          <FinishDistribution driver={driver} color={color} />

          {/* Model explanation pills */}
          <div className="space-y-2.5 pt-1">
            <div className="text-xs font-semibold text-zinc-400 uppercase tracking-wide">
              What moves this prediction
            </div>
            <div className="flex flex-wrap gap-3">
              {driver.top_factors.length ? (
                driver.top_factors.map((factor) => (
                  <span
                    key={factor}
                    className={`px-3 py-1.5 rounded-lg text-[13px] font-medium border ${
                      factor.startsWith('+')
                        ? 'text-emerald-300 bg-emerald-500/10 border-emerald-500/25'
                        : factor.startsWith('-') || factor.startsWith('−')
                        ? 'text-red-300 bg-red-500/10 border-red-500/25'
                        : 'text-zinc-300 bg-white/[0.04] border-white/[0.1]'
                    }`}
                  >
                    {factor.replace(/^[+−-] ~?/, '').trim()}
                  </span>
                ))
              ) : (
                <span className="text-[11px] font-mono text-zinc-500">—</span>
              )}
            </div>
          </div>

          <ModelInputs inputs={driver.explanation?.ml_inputs} />

          {/* Engine Room: collapsible configuration trace */}
          <EngineRoom engine={engine} />
        </div>
      </div>
    );
  },
);

/* ------------------------------------------------------------------ */
/* Predicted grid row (bigger)                                         */
/* ------------------------------------------------------------------ */

const PredictedRow: React.FC<{
  driver: DriverPrediction;
  index: number;
  leaderPosition: number;
  isSelected: boolean;
  onSelect: () => void;
}> = memo(function PredictedRow({ driver, index, leaderPosition, isSelected, onSelect }) {
  const fullName = formatDriverName(driver.full_name, driver.name_acronym);
  const gapToLeader = driver.predicted_position - leaderPosition;
  const isWinner = index === 0;

  return (
    <button
      onClick={onSelect}
      className={`w-full group relative flex items-center h-24 px-4 rounded-2xl border text-left transition-colors duration-200 overflow-hidden ${
        isSelected
          ? 'bg-white/[0.08] border-white/[0.2] shadow-[0_4px_24px_rgba(0,0,0,0.45)]'
          : 'bg-white/[0.02] border-white/[0.05] hover:bg-white/[0.05] hover:border-white/[0.12]'
      }`}
    >
      {/* Livery accent */}
      <div
        className="absolute left-0 top-2 bottom-2 w-1.5 rounded-full transition-all"
        style={{
          backgroundColor: driver.team_colour,
          boxShadow: isSelected ? `0 0 14px ${driver.team_colour}` : 'none',
          opacity: isSelected ? 1 : 0.5,
        }}
      />

      <div className="flex items-center gap-4 flex-1 min-w-0 pl-2">
        {/* Predicted position — ALWAYS the leaderboard rank, so it matches
            the detail panel on the left */}
        <span
          className={`w-12 shrink-0 text-center font-mono font-black text-2xl ${
            isWinner ? 'text-yellow-400' : 'text-zinc-300'
          }`}
        >
          P{index + 1}
        </span>

        <DriverAvatar driver={driver} size="lg" />

        {/* Name & team — no min-width floor: the block truncates gracefully
            instead of forcing neighbours to overflow into each other */}
        <div className="min-w-0 flex-1">
          <div className="flex items-baseline gap-2 min-w-0">
            <span
              className="shrink-0 text-lg tracking-wide text-white"
              style={{ fontFamily: 'Formula1-Display-Bold, Formula1-Bold, sans-serif' }}
            >
              {driver.name_acronym}
            </span>
            <span className="min-w-0 text-sm text-zinc-200 truncate leading-tight">
              {fullName}
            </span>
          </div>
          <div className="flex items-center gap-1.5 mt-1 min-w-0">
            <span className="min-w-0 text-xs font-medium text-zinc-400 truncate">{driver.team_name}</span>
            <span className="shrink-0 text-xs font-mono text-zinc-500 whitespace-nowrap">
              · grid {driver.grid_position ? `P${driver.grid_position}` : '—'}
            </span>
          </div>
        </div>
      </div>

      {/* Win chance: percentage stacked over a short progress bar — compact
          fixed width, so the name column keeps the row's free space */}
      <div className="hidden sm:block shrink-0 w-20 ml-3">
        <GlassInfo hintKey="winChance">
          <div className="flex flex-col gap-1.5 w-full">
            <span className="text-right text-sm font-mono font-bold text-white leading-none">
              {pct(driver.p_win)}
            </span>
            <div className="h-1.5 rounded-full bg-white/[0.06] overflow-hidden">
              <div
                className="h-full rounded-full transition-all duration-700"
                style={{
                  width: `${Math.max(driver.p_win * 100, driver.p_win > 0 ? 1.5 : 0)}%`,
                  backgroundColor: driver.team_colour,
                }}
              />
            </div>
          </div>
        </GlassInfo>
      </div>

      {/* Podium / points / expected points — only from 2xl up: in the 5-column
          layout the row is too narrow for these extra columns (values stay
          visible in the detail panel on the left). */}
      <div className="hidden 2xl:flex items-center gap-1.5 shrink-0 ml-4 font-mono">
        <GlassInfo hintKey="podiumChance">
          <span className="text-xs text-zinc-400 uppercase hover:text-white cursor-help">
            Pod.{' '}
            <span className="text-sm font-bold text-zinc-100">{pct(driver.p_podium)}</span>
          </span>
        </GlassInfo>
        <span className="text-zinc-700 mx-1.5">|</span>
        <GlassInfo hintKey="pointsChance">
          <span className="text-xs text-zinc-400 uppercase hover:text-white cursor-help">
            Pts{' '}
            <span className="text-sm font-bold text-zinc-100">{pct(driver.p_points)}</span>
          </span>
        </GlassInfo>
        <span className="text-zinc-700 mx-1.5">|</span>
        <GlassInfo hintKey="expectedPoints">
          <span className="text-xs text-zinc-400 uppercase hover:text-white cursor-help">
            Ø{' '}
            <span className="text-sm font-bold text-emerald-400">
              {driver.expected_points.toFixed(1)}
            </span>
          </span>
        </GlassInfo>
      </div>

      {/* Gap in positions — only from xl up so the 5-column grid rows
          never overflow at lg widths */}
      <div className="hidden xl:block shrink-0 ml-3 w-12 text-right">
        {gapToLeader > 0.25 ? (
          <span className="text-sm font-mono text-zinc-400">−{gapToLeader.toFixed(0)}</span>
        ) : null}
      </div>
    </button>
  );
});

/* ------------------------------------------------------------------ */
/* Panel: context ribbon, podium, detail, predicted grid               */
/* ------------------------------------------------------------------ */

interface PredictionsPanelProps {
  /** Reports the selected prediction driver's team colour up to the App
   *  shell so the ambient livery glow follows the Predictions tab pick */
  onActiveColorChange?: (color: string) => void;
}

export const PredictionsPanel: React.FC<PredictionsPanelProps> = memo(function PredictionsPanel({
  onActiveColorChange,
}) {
  const [raceSessions, setRaceSessions] = useState<Session[]>([]);
  const [qualiDoneMeetings, setQualiDoneMeetings] = useState<Set<number>>(new Set());
  const [selected, setSelected] = useState<Session | null>(null);
  const [prediction, setPrediction] = useState<RacePrediction | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [selectedNumber, setSelectedNumber] = useState<number | null>(null);
  const now = useMemo(() => new Date().toISOString(), []);
  const year = new Date().getFullYear();

  // 1. Load the race calendar; start on the race that is up next and can
  //    already be predicted — a weekend is predictable once its qualifying
  //    has run (grid + pace data exist), the race itself may still be ahead.
  //    This is what makes same-day race predictions possible. Upcoming
  //    weekends whose qualifying hasn't happened yet stay locked.
  useEffect(() => {
    let cancelled = false;
    (async () => {
      try {
        const [allRaces, allQualifying] = await Promise.all([
          fetchSessions(year, 'Race'),
          fetchSessions(year, 'Qualifying'),
        ]);
        if (cancelled) return;
        // Cancelled weekends have no race to predict: never offer them
        const sessions = allRaces.filter((s) => s.is_cancelled !== true);
        const qualifying = allQualifying.filter((s) => s.is_cancelled !== true);
        const qualiDone = new Set(
          qualifying
            .filter((q) => q.date_start < now)
            .map((q) => q.meeting_key),
        );
        setQualiDoneMeetings(qualiDone);
        const predictable = sessions.filter(
          (s) => s.date_start < now || qualiDone.has(s.meeting_key),
        );
        const nextUpcoming = predictable
          .filter((s) => s.date_start >= now)
          .sort((a, b) => a.date_start.localeCompare(b.date_start))[0];
        const latestCompleted = predictable
          .filter((s) => s.date_start < now)
          .sort((a, b) => b.date_start.localeCompare(a.date_start))[0];
        setRaceSessions(sessions);
        setSelected(nextUpcoming ?? latestCompleted ?? null);
        if (!predictable.length) {
          setError('No completed race weekend has data yet — predictions unlock after qualifying.');
          setLoading(false);
        }
      } catch (err) {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : 'Failed to load race calendar');
          setLoading(false);
        }
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [now, year]);

  // 2. Load prediction whenever the weekend changes
  useEffect(() => {
    if (!selected) return;
    let cancelled = false;
    setLoading(true);
    setError(null);
    fetchRacePrediction(selected.session_key)
      .then((res) => {
        if (cancelled) return;
        setPrediction(res);
        setSelectedNumber(res.predictions[0]?.driver_number ?? null);
      })
      .catch((err) => {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : 'Prediction failed');
          setPrediction(null);
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [selected]);

  const selectedDriver = useMemo(
    () => prediction?.predictions.find((p) => p.driver_number === selectedNumber) ?? null,
    [prediction, selectedNumber],
  );
  const podium = useMemo(
    () => (prediction ? prediction.predictions.slice(0, 3) : []),
    [prediction],
  );

  // Ambient livery: report the picked driver's team colour upward. Fires on
  // the automatic top-probability default pick and on every manual selection
  // in the predicted grid, so the background fades to that team's colour.
  useEffect(() => {
    if (!onActiveColorChange) return;
    onActiveColorChange(selectedDriver?.team_colour ?? '');
  }, [onActiveColorChange, selectedDriver]);

  return (
    <div className="relative flex-1 flex flex-col min-h-0 gap-3">
      {/* Loading overlay: whenever a prediction is being computed (tab switch
          or weekend change) a clear spinner covers the (stale) workspace */}
      {loading && (
        <div className="absolute inset-0 z-50 flex items-center justify-center bg-black/55 backdrop-blur-sm rounded-2xl">
          <div className="flex flex-col items-center gap-3 px-8 py-6 rounded-2xl border border-white/[0.12] bg-zinc-950/90 shadow-[0_16px_48px_rgba(0,0,0,0.7)]">
            <div className="h-8 w-8 rounded-full border-2 border-red-500 border-t-transparent animate-spin" />
            <span className="text-[11px] font-mono tracking-widest text-zinc-300 uppercase">
              Simulating 4,000 races…
            </span>
          </div>
        </div>
      )}
      {/* Weekend selector + context ribbon */}
      <div className="flex flex-wrap items-center gap-2.5 shrink-0">
        <div className="relative flex items-center bg-white/[0.04] px-3 py-2 rounded-xl border border-white/[0.08]">
          <Trophy size={14} className="text-yellow-400 mr-2 shrink-0" />
          <select
            aria-label="Grand Prix"
            className="bg-transparent text-sm font-bold text-white focus:outline-none focus-visible:ring-2 focus-visible:ring-red-400 rounded cursor-pointer pr-3"
            value={selected?.session_key ?? ''}
            onChange={(e) => {
              const found = raceSessions.find((s) => s.session_key === Number(e.target.value));
              if (found) setSelected(found);
            }}
          >
            {raceSessions.map((s) => {
              const upcoming = s.date_start >= now;
              const locked = upcoming && !qualiDoneMeetings.has(s.meeting_key);
              return (
                <option
                  key={s.session_key}
                  value={s.session_key}
                  disabled={locked}
                  className="bg-zinc-950"
                >
                  {s.country_name} — {s.circuit_short_name}
                  {locked ? '  ·  no data yet' : ''}
                </option>
              );
            })}
          </select>
        </div>

        {raceSessions.some(
          (s) => s.date_start >= now && !qualiDoneMeetings.has(s.meeting_key),
        ) && (
          <span className="hidden xl:flex items-center gap-1.5 text-[10px] font-mono text-zinc-500">
            upcoming races are locked until their qualifying has run
          </span>
        )}

        {prediction && (
          <>
            <GlassInfo
              hintKey="weather"
              extra={
                prediction.context.weather_samples != null
                  ? `${prediction.context.weather_samples.toLocaleString()} OpenF1 weather samples aggregated across all weekend sessions.`
                  : undefined
              }
            >
              <span
                className={`cursor-help flex items-center gap-1.5 px-3 py-2 rounded-xl text-xs font-mono font-bold border ${
                  prediction.context.rain
                    ? 'text-sky-300 bg-sky-500/10 border-sky-500/30'
                    : 'text-zinc-200 bg-white/[0.04] border-white/[0.08]'
                }`}
              >
                {prediction.context.rain ? <CloudRain size={14} /> : <Sun size={14} />}
                {prediction.context.rain ? 'RAIN RISK' : 'DRY'}
              </span>
            </GlassInfo>
            {prediction.context.track_temp != null && (
              <span className="flex items-center gap-1.5 px-3 py-2 rounded-xl text-xs font-mono text-zinc-200 bg-white/[0.04] border border-white/[0.08]">
                <Thermometer size={14} className="text-zinc-500" />
                {prediction.context.track_temp}°C Track
                {prediction.context.air_temp != null && (
                  <span className="text-zinc-500">/ {prediction.context.air_temp}°C Air</span>
                )}
              </span>
            )}
            <GlassInfo hintKey="engine">
              <span className="cursor-help flex items-center gap-1.5 px-3 py-2 rounded-xl text-xs font-mono text-zinc-200 bg-white/[0.04] border border-white/[0.08] hover:border-white/[0.2]">
                <Cpu
                  size={14}
                  className={
                    prediction.context.model_source.startsWith('xgboost')
                      ? 'text-emerald-400'
                      : 'text-zinc-500'
                  }
                />
                {prediction.context.model_source.startsWith('xgboost')
                  ? 'XGBOOST + BASELINE'
                  : 'BASELINE ENGINE'}
                <span className="text-[9px] text-zinc-600 ml-1">MC ×4000</span>
              </span>
            </GlassInfo>
            {prediction.context.grid_provisional === true && (
              <span
                className="flex items-center gap-1.5 px-3 py-2 rounded-xl text-[11px] font-mono text-amber-200 bg-amber-500/[0.07] border border-amber-500/25"
                title="The grid is not the official starting grid, so grid penalties and pit-lane starts may be missing."
              >
                <AlertTriangle size={13} className="shrink-0 text-amber-400" />
                Provisional grid: penalties may be missing
                {prediction.context.grid_source && (
                  <span className="text-amber-200/60">({prediction.context.grid_source})</span>
                )}
              </span>
            )}
          </>
        )}
      </div>

      {/* Error banner */}
      {error && (
        <div role="alert" className="shrink-0 px-4 py-2.5 rounded-xl bg-red-950/70 border border-red-500/50 text-red-200 text-xs flex items-center gap-2">
          <AlertTriangle size={14} className="shrink-0" />
          <span className="min-w-0 break-words">
            {selected && !loading ? `${selected.country_name} (${selected.circuit_short_name}): ` : ''}
            {error}
          </span>
        </div>
      )}

      {/* Loading skeleton */}
      {loading && !prediction && (
        <div className="flex-1 grid grid-cols-1 md:grid-cols-3 gap-3 content-start">
          {Array.from({ length: 9 }).map((_, i) => (
            <div
              key={i}
              className="h-24 rounded-2xl bg-white/[0.02] border border-white/[0.04] animate-pulse"
            />
          ))}
        </div>
      )}

      {prediction && (
        <PredictionPipeline context={prediction.context} drivers={prediction.predictions} />
      )}

      {/* Workspace */}
      {prediction && (
        <div className="flex-1 grid grid-cols-1 lg:grid-cols-12 gap-4 min-h-0">
          {/* Left: podium + (selection?) detail, nearly full height.
              Deliberately wider than the leaderboard (7/12 vs 5/12): this
              column carries the readable detail breakdown, the grid rows
              are glanceable numbers. */}
          <div className="lg:col-span-7 flex flex-col gap-3 min-h-0">
            {/* Podium: P2 — P1 (raised, featured) — P3; three equal cards
                spread across the FULL width of the left column */}
            <div className="shrink-0 flex items-end justify-between gap-4 w-full">
              {podium.length >= 3 ? (
                <>
                  <div className="flex-1 min-w-0">
                    <PodiumStep
                      driver={podium[1]}
                      place={2}
                      height="14.5rem"
                      featured={false}
                      isSelected={selectedNumber === podium[1].driver_number}
                      onSelect={() => setSelectedNumber(podium[1].driver_number)}
                    />
                  </div>
                  <div className="flex-1 min-w-0 z-10">
                    <PodiumStep
                      driver={podium[0]}
                      place={1}
                      height="16rem"
                      featured
                      isSelected={selectedNumber === podium[0].driver_number}
                      onSelect={() => setSelectedNumber(podium[0].driver_number)}
                    />
                  </div>
                  <div className="flex-1 min-w-0">
                    <PodiumStep
                      driver={podium[2]}
                      place={3}
                      height="13rem"
                      featured={false}
                      isSelected={selectedNumber === podium[2].driver_number}
                      onSelect={() => setSelectedNumber(podium[2].driver_number)}
                    />
                  </div>
                </>
              ) : (
                <div className="w-full h-32 rounded-2xl bg-white/[0.02] border border-white/[0.04] animate-pulse" />
              )}
            </div>

            {/* Full-height detail (default: race leader preselected).
                rank = index in the sorted prediction list + 1 — guarantees
                the P number here ALWAYS matches the leaderboard on the right */}
            {selectedDriver ? (
              <DriverDetail
                driver={selectedDriver}
                engine={prediction.context.engine ?? undefined}
                rank={
                  (prediction.predictions.findIndex(
                    (p) => p.driver_number === selectedDriver.driver_number,
                  ) + 1) || 1
                }
                onClose={() => setSelectedNumber(null)}
              />
            ) : (
              <div className="flex-1 min-h-0 rounded-2xl border border-dashed border-white/[0.08] bg-white/[0.015] flex flex-col items-center justify-center gap-2 text-center p-6">
                <MousePointerClick size={20} className="text-zinc-600" />
                <p className="text-[13px] text-zinc-400">
                  Select any driver on the right or on the podium for the full prediction breakdown
                </p>
              </div>
            )}
          </div>

          {/* Right: full predicted grid */}
          <div className="lg:col-span-5 flex flex-col min-h-0 overflow-hidden rounded-2xl border border-white/[0.08] bg-gradient-to-b from-white/[0.03] to-black/60 shadow-[0_16px_40px_rgba(0,0,0,0.5)] backdrop-blur-2xl">
            <div className="flex items-center justify-between border-b border-white/[0.06] px-5 py-4 bg-white/[0.02]">
              <div>
                <h3 className="text-base font-extrabold tracking-wider text-white uppercase">
                  Predicted Race Outcome
                </h3>
                <p className="text-xs font-medium text-zinc-400">
                  {[prediction.context.circuit, prediction.context.country].filter(Boolean).join(' · ') || '—'} — hover any number for
                  its meaning, click a row for the full breakdown
                </p>
              </div>
            </div>
            <div className="flex-1 overflow-y-auto p-4 space-y-2.5 custom-scrollbar">
              {prediction.predictions.map((driver, index) => (
                <PredictedRow
                  key={driver.driver_number}
                  driver={driver}
                  index={index}
                  leaderPosition={prediction.predictions[0].predicted_position}
                  isSelected={selectedNumber === driver.driver_number}
                  onSelect={() =>
                    setSelectedNumber(
                      selectedNumber === driver.driver_number ? null : driver.driver_number,
                    )
                  }
                />
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
});
