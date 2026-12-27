import { StrategyAnalysis, StrategyCurvePoint } from '../../types/f1';
import { COMPOUND_STYLE } from '../../utils/strategy';
import { T_CAPTION, T_TITLE } from '../detailStyles';
import { TyreBadge, useSize } from './shared';

const PAD = { left: 42, right: 16, top: 6, bottom: 18 };

export function DegradationChart({ analysis }: { analysis: StrategyAnalysis }) {
  const [ref, { width, height }] = useSize<HTMLDivElement>();
  const usable = analysis.compounds.filter((c) => c.usable);
  const blocked = analysis.compounds.filter((c) => !c.usable);
  const points = usable.flatMap((c) => c.curve);
  const maxAge = Math.max(1, ...points.map((p) => p.age));
  const values = points.flatMap((p) => [p.p10, p.p90, p.delta_s]).filter((v): v is number => v !== null);
  const low = Math.floor(Math.min(0, ...values));
  const high = Math.ceil(Math.max(1, ...values));

  const w = Math.max(width - PAD.left - PAD.right, 1);
  const h = Math.max(height - PAD.top - PAD.bottom, 1);
  const x = (age: number) => PAD.left + (age / maxAge) * w;
  const y = (v: number) => PAD.top + (1 - (v - low) / (high - low)) * h;
  const line = (curve: StrategyCurvePoint[]) =>
    curve
      .filter((p) => p.delta_s !== null)
      .map((p, i) => `${i ? 'L' : 'M'}${x(p.age).toFixed(1)} ${y(p.delta_s!).toFixed(1)}`)
      .join('');
  const band = (curve: StrategyCurvePoint[]) => {
    const ok = curve.filter((p) => p.p10 !== null && p.p90 !== null);
    const top = ok.map((p) => `${x(p.age).toFixed(1)} ${y(p.p90!).toFixed(1)}`);
    const bottom = [...ok].reverse().map((p) => `${x(p.age).toFixed(1)} ${y(p.p10!).toFixed(1)}`);
    return ok.length ? `M${[...top, ...bottom].join('L')}Z` : '';
  };
  const loss = analysis.pit_loss;
  const seconds = (v: number | null) => (v === null ? 'n/a' : `${v.toFixed(1)} s`);

  return (
    <>
      <div className="flex flex-wrap items-baseline justify-between gap-x-2">
        <h2 className={T_TITLE}>Tyre degradation</h2>
        <span className={T_CAPTION}>Fitted model · dashed: extrapolated</span>
      </div>
      {usable.length > 0 ? (
        <>
          <div ref={ref} className="relative h-44 min-h-[5rem] lg:h-auto lg:flex-1">
            {width > 0 && height > 0 && (
              <svg
                width={width}
                height={height}
                className="absolute inset-0"
                role="img"
                aria-label={`Lap time lost by tyre age. ${usable
                  .map((c) => `${c.compound.toLowerCase()} ${c.degradation_s_per_lap?.toFixed(3) ?? 'n/a'} seconds per lap`)
                  .join(', ')}`}
              >
                {[low, (low + high) / 2, high].map((t) => (
                  <g key={t}>
                    <line x1={PAD.left} x2={PAD.left + w} y1={y(t)} y2={y(t)} stroke="rgba(255,255,255,0.07)" />
                    <text x={PAD.left - 5} y={y(t) + 4} textAnchor="end" className="fill-zinc-400 font-mono text-caption">
                      {t > 0 ? '+' : ''}
                      {Number.isInteger(t) ? t : t.toFixed(1)}s
                    </text>
                  </g>
                ))}
                {[0, Math.round(maxAge / 2), maxAge].map((t) => (
                  <text key={t} x={x(t)} y={height - 4} textAnchor={t === 0 ? 'start' : t === maxAge ? 'end' : 'middle'} className="fill-zinc-400 font-mono text-caption">
                    {t === maxAge ? `${t} laps old` : t}
                  </text>
                ))}
                {usable.map((c) => {
                  const { colour, letter } = COMPOUND_STYLE[c.compound];
                  const seen = c.curve.filter((p) => !p.extrapolated);
                  const beyond = c.curve.filter((p, i) => p.extrapolated || c.curve[i + 1]?.extrapolated);
                  const end = [...c.curve].reverse().find((p) => p.delta_s !== null);
                  return (
                    <g key={c.compound}>
                      <path d={band(c.curve)} fill={colour} opacity={0.14} />
                      <path d={line(seen)} fill="none" stroke={colour} strokeWidth={2} />
                      <path d={line(beyond)} fill="none" stroke={colour} strokeWidth={2} strokeDasharray="4 4" />
                      {end && (
                        <text x={x(end.age) + 4} y={y(end.delta_s!) + 4} className="text-caption font-semibold" fill={colour}>
                          {letter}
                        </text>
                      )}
                    </g>
                  );
                })}
              </svg>
            )}
          </div>
          <ul className="flex flex-wrap gap-x-4 gap-y-1">
            {usable.map((c) => (
              <li key={c.compound} className="flex items-center gap-1.5">
                <TyreBadge compound={c.compound} />
                <span className="font-mono text-caption tabular-nums text-zinc-200">
                  {c.degradation_s_per_lap === null ? '—' : `+${c.degradation_s_per_lap.toFixed(3)} s/lap`}
                </span>
              </li>
            ))}
          </ul>
        </>
      ) : (
        <p className="text-body text-zinc-400">No compound can be modelled in this race.</p>
      )}
      <div className="shrink-0 space-y-1">
        {blocked.map((c) => (
          <p key={c.compound} className="flex items-start gap-1.5 text-caption text-zinc-400">
            <TyreBadge compound={c.compound} />
            <span className="pt-0.5">{c.reason ?? 'Cannot be modelled.'}</span>
          </p>
        ))}
        <p className={T_CAPTION}>
          Estimated pit loss: <span className="font-mono tabular-nums">{seconds(loss.green_s)}</span> green,{' '}
          <span className="font-mono tabular-nums">{seconds(loss.neutral_s)}</span> SC/VSC
          {loss.neutral_source === 'assumed_share_of_green' ? ' (assumed)' : ''}
        </p>
      </div>
    </>
  );
}
