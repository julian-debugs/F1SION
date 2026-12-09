import { memo } from 'react';
import { Brain } from 'lucide-react';
import type { MlInput } from '../types/f1';
import { CollapsibleSection } from './CollapsibleSection';
import { INFO_BADGE, T_BODY, T_CAPTION, T_LABEL, WARN_BADGE } from './detailStyles';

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
  const has = !!inputs && inputs.length > 0;
  const summary = has
    ? `${inputs.length} inputs · ${inputs.filter((m) => m.imputed).length} imputed`
    : 'baseline only';
  return (
    <CollapsibleSection icon={Brain} title="What the learned model saw" summary={summary}>
      <div>
        <span className={`px-1.5 py-0.5 text-caption font-semibold ${INFO_BADGE}`}>MODEL PREDICTION</span>
      </div>
      {!has ? (
        <p className={T_BODY}>
          The deterministic baseline served this response, so there was no learned-model input.
        </p>
      ) : (
        <>
          <div className="overflow-x-auto rounded-lg border border-white/[0.07]">
            <table className="w-full text-body">
              <caption className="sr-only">
                Inputs fed to the learned model for this driver: raw value, value received, imputation and source
              </caption>
              <thead>
                <tr className={`text-left uppercase tracking-wide ${T_CAPTION}`}>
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
                    className={`border-t border-white/[0.07] align-top ${m.used_by_model ? '' : 'text-zinc-500'}`}
                  >
                    <th scope="row" className={`text-left px-2 py-1.5 whitespace-nowrap ${m.used_by_model ? T_LABEL : 'text-body font-medium text-zinc-500'}`}>
                      {m.label}
                      {!m.used_by_model && (
                        <span className={`block font-normal italic ${T_CAPTION}`}>
                          not used by the shipped model
                        </span>
                      )}
                    </th>
                    <td className="px-2 py-1.5 text-right font-mono tabular-nums text-body">
                      {m.value == null ? <span className="text-amber-300">missing</span> : fmt(m.value)}
                    </td>
                    <td className="px-2 py-1.5 text-right font-mono tabular-nums text-body whitespace-nowrap">
                      {fmt(m.model_input)}
                      {m.imputed && (
                        <div className="mt-0.5">
                          <span className={`px-1 font-sans text-caption font-semibold ${WARN_BADGE}`}>
                            IMPUTED
                          </span>
                          <span className={`block font-sans whitespace-normal ${T_CAPTION}`}>
                            {m.fill ? FILL_TEXT[m.fill] ?? m.fill : 'fill method not reported'}
                          </span>
                        </div>
                      )}
                    </td>
                    <td className="px-2 py-1.5 text-body text-zinc-400 min-w-[8rem]">{m.source}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className={T_CAPTION}>
            Imputed values are fed to the model only; the feature values shown elsewhere stay missing.
            Actual results are not shown here.
          </p>
        </>
      )}
    </CollapsibleSection>
  );
});
