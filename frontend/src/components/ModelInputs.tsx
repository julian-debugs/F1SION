import { memo } from 'react';
import type { MlInput } from '../types/f1';

const FILL_TEXT: Record<string, string> = {
  training_median: 'filled with the training-set median',
  fallback_constant: 'filled with a fixed fallback constant',
};

const fmt = (v: number): string => {
  if (!Number.isFinite(v)) return 'n/a';
  return Number.isInteger(v) ? String(v) : v.toFixed(3);
};

/**
 * Learned-model input lineage for one driver. MODEL PREDICTION input,
 * not an actual result. Imputed values reach the model only.
 */
export const ModelInputs = memo(function ModelInputs({ inputs }: { inputs?: MlInput[] | null }) {
  return (
    <section aria-label="What the learned model saw" className="space-y-2 pt-1">
      <div className="flex flex-wrap items-center gap-2">
        <h4 className="text-xs font-semibold text-zinc-400 uppercase tracking-wide">
          What the learned model saw
        </h4>
        <span className="px-1.5 py-0.5 rounded border text-[10px] font-mono text-red-200 border-red-400/30 bg-red-500/[0.08]">
          MODEL PREDICTION
        </span>
      </div>
      {!inputs || inputs.length === 0 ? (
        <p className="text-xs text-zinc-400">
          The deterministic baseline served this response, so there was no learned-model input.
        </p>
      ) : (
        <>
          <div className="overflow-x-auto rounded-lg border border-white/[0.06]">
            <table className="w-full text-xs">
              <caption className="sr-only">
                Inputs fed to the learned model for this driver: raw value, value received, imputation and source
              </caption>
              <thead>
                <tr className="text-left text-[10px] uppercase tracking-wide text-zinc-500">
                  <th scope="col" className="font-semibold px-2 py-1.5">Input</th>
                  <th scope="col" className="font-semibold px-2 py-1.5 text-right">Raw</th>
                  <th scope="col" className="font-semibold px-2 py-1.5 text-right">Model got</th>
                  <th scope="col" className="font-semibold px-2 py-1.5">Source</th>
                </tr>
              </thead>
              <tbody>
                {inputs.map((m) => (
                  <tr
                    key={m.feature}
                    className={`border-t border-white/[0.05] align-top ${m.used_by_model ? '' : 'text-zinc-500'}`}
                  >
                    <th scope="row" className="font-medium text-left px-2 py-1.5 whitespace-nowrap text-zinc-300">
                      <span className={m.used_by_model ? '' : 'text-zinc-500'}>{m.label}</span>
                      {!m.used_by_model && (
                        <span className="block text-[10px] font-normal italic text-zinc-500">
                          not used by the shipped model
                        </span>
                      )}
                    </th>
                    <td className="px-2 py-1.5 text-right font-mono tabular-nums">
                      {m.value == null ? <span className="text-amber-300">missing</span> : fmt(m.value)}
                    </td>
                    <td className="px-2 py-1.5 text-right font-mono tabular-nums whitespace-nowrap">
                      {fmt(m.model_input)}
                      {m.imputed && (
                        <div className="mt-0.5">
                          <span className="px-1 rounded border border-amber-500/40 bg-amber-500/10 text-[10px] font-sans font-semibold text-amber-300">
                            IMPUTED
                          </span>
                          <span className="block font-sans text-[10px] text-zinc-400 whitespace-normal">
                            {m.fill ? FILL_TEXT[m.fill] ?? m.fill : 'fill method not reported'}
                          </span>
                        </div>
                      )}
                    </td>
                    <td className="px-2 py-1.5 text-zinc-400 min-w-[8rem]">{m.source}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="text-[11px] text-zinc-500">
            Imputed values are fed to the model only; the feature values shown elsewhere stay missing.
            Actual results are not shown here.
          </p>
        </>
      )}
    </section>
  );
});
