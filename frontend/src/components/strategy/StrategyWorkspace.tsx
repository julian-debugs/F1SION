import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import { AlertTriangle, ChevronDown, RotateCcw } from 'lucide-react';
import { StrategyAnalysis, StrategyChange } from '../../types/f1';
import { activeChanges, refusedDriver } from '../../utils/strategy';
import { Panel } from '../ui/Panel';
import { InfoBubble } from '../ui/InfoBubble';
import { ERROR_BOX, HEADING, ICON, T_CAPTION, T_TITLE } from '../detailStyles';
import { StintEditor } from './StintEditor';
import { Headline, ResultList, ResultTitle } from './ResultList';
import { LapChart } from './LapChart';
import { DegradationChart } from './DegradationChart';
import { useSimulation } from './useSimulation';
import { BUTTON } from './shared';

const LIMITS = [
  'Rivals do not react. Safety cars and incidents stay as they happened.',
  'An unchanged car can be held up by a changed one, but it never gets faster than in reality.',
  'Overtaking uses one average rate for all circuits.',
  'Tyre wear is linear, so long stints tend to look too good.',
  'Remaining tyre sets are not checked.',
];

/** The first editor card: the best-placed editable driver behind the winner. */
function firstOpen(analysis: StrategyAnalysis): number[] {
  const pick = analysis.drivers
    .filter((d) => d.editable && d.real_position !== null && d.real_position > 1)
    .sort((a, b) => a.real_position! - b.real_position!)[0];
  return analysis.supported && pick ? [pick.driver_number] : [];
}

/** Everything about one race. Mounted per session, so switching races resets it. */
export function StrategyWorkspace({ analysis, picker }: { analysis: StrategyAnalysis; picker: ReactNode }) {
  const [open, setOpen] = useState<number[]>(() => firstOpen(analysis));
  const [edits, setEdits] = useState<Record<number, StrategyChange>>({});
  const [focused, setFocused] = useState<number | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [showAssumptions, setShowAssumptions] = useState(false);
  const toggleRef = useRef<HTMLButtonElement>(null);

  const changes = useMemo(() => activeChanges(analysis.drivers, edits), [analysis, edits]);
  const { scenario, status, message, retry } = useSimulation(analysis.session_key, changes);
  const outdated = scenario !== null && status === 'refused';
  const refusedNumber = message ? refusedDriver(message, analysis.drivers) : null;
  const refusal = message ? { driver: refusedNumber, message } : null;
  const generalError = message && (refusedNumber === null || !open.includes(refusedNumber)) ? message : null;

  const onToggle = useCallback((n: number) => {
    setNotice(null);
    setOpen((list) => (list.includes(n) ? list.filter((x) => x !== n) : [...list, n]));
    // Closing a card also takes its change out of the scenario
    setEdits((all) => {
      const { [n]: _removed, ...rest } = all;
      return rest;
    });
  }, []);
  const onEdit = useCallback((change: StrategyChange) => {
    setNotice(null);
    setEdits((all) => ({ ...all, [change.driver_number]: change }));
  }, []);

  useEffect(() => {
    if (!showAssumptions) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== 'Escape') return;
      setShowAssumptions(false);
      toggleRef.current?.focus();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [showAssumptions]);

  const chip = status === 'pending' ? 'Simulating…' : status === 'refused' ? (outdated ? 'Outdated: last valid scenario' : 'Not simulated') : null;

  return (
    <>
      <Panel className="relative z-20 flex flex-wrap items-center gap-x-3 gap-y-1.5 px-3 py-1.5">
        {picker}
        {scenario ? (
          <span className="rounded border border-dashed border-violet-200/50 bg-violet-200/[0.06] px-1.5 text-caption font-semibold leading-5 text-violet-100">
            HYPOTHETICAL SCENARIO
          </span>
        ) : analysis.supported ? (
          <span className="rounded border border-white/[0.2] px-1.5 text-caption font-semibold leading-5 text-zinc-200">
            ACTUAL RACE
          </span>
        ) : (
          <span className="rounded border border-amber-500/40 bg-amber-500/10 px-1.5 text-caption font-semibold leading-5 text-amber-300">
            ACTUAL DATA ONLY
          </span>
        )}
        <span className={T_CAPTION}>
          {analysis.race_laps} laps{changes.length > 0 && ` · ${changes.length} driver${changes.length > 1 ? 's' : ''} changed`}
        </span>
        <span className="ml-auto flex items-center gap-1.5">
          <button type="button" className={BUTTON} disabled={Object.keys(edits).length === 0} onClick={() => setEdits({})}>
            <RotateCcw size={ICON.sm} aria-hidden /> Reset all
          </button>
          <button
            ref={toggleRef}
            type="button"
            className={BUTTON}
            aria-expanded={showAssumptions}
            onClick={() => setShowAssumptions((v) => !v)}
          >
            Assumptions <ChevronDown size={ICON.sm} aria-hidden />
          </button>
          <InfoBubble label="Limits of the model">
            <ul className="list-disc space-y-1 pl-4">
              {LIMITS.map((l) => (
                <li key={l}>{l}</li>
              ))}
            </ul>
          </InfoBubble>
        </span>
        {showAssumptions && (
          <div
            className="glass-strong absolute right-0 top-full mt-2 max-h-[60vh] w-[34rem] max-w-full overflow-y-auto rounded-2xl !bg-[#0b0d13] p-4"
            role="region"
            aria-label="Model assumptions"
          >
            <h2 className={`${T_TITLE} mb-2`}>Model assumptions</h2>
            <ul className="space-y-2">
              {analysis.assumptions.map((a) => (
                <li key={a.key} className="text-body text-zinc-200">
                  {a.text}
                  {a.value !== null && <span className="font-mono tabular-nums text-white"> {a.value}</span>}
                  <span className={`${T_CAPTION} block`}>Basis: {a.evidence.replace(/_/g, ' ')}</span>
                </li>
              ))}
            </ul>
          </div>
        )}
      </Panel>

      {generalError && (
        <div role="alert" className={`${ERROR_BOX} flex flex-wrap items-center gap-2 px-3 py-1.5 text-body`}>
          <AlertTriangle size={ICON.md} className="shrink-0" aria-hidden />
          <span className="min-w-0 flex-1 break-words">Not simulated. {generalError}</span>
          <button type="button" className={BUTTON} onClick={retry}>
            Retry
          </button>
        </div>
      )}

      {/* Narrow: one scrolling column (editor, result, chart, tyres). Wide: two columns. */}
      <div className="grid grid-cols-1 gap-3 lg:min-h-0 lg:flex-1 lg:grid-cols-12 lg:grid-rows-1">
        <div className="contents lg:col-span-7 lg:flex lg:min-h-0 lg:flex-col lg:gap-3 xl:col-span-8">
          <Panel className="order-1 flex min-w-0 flex-col gap-2 p-3 lg:max-h-[58%] lg:shrink-0 lg:overflow-y-auto">
            <StintEditor
              analysis={analysis}
              open={open}
              edits={edits}
              refusal={refusal}
              onToggle={onToggle}
              onEdit={onEdit}
              notice={notice}
              onNotice={setNotice}
            />
          </Panel>
          <Panel className="order-3 flex min-w-0 flex-col gap-1.5 p-3 lg:min-h-0 lg:flex-1">
            <LapChart analysis={analysis} scenario={scenario} open={open} focused={focused} outdated={outdated} />
          </Panel>
        </div>
        {/* Short screens give the result the whole column; the tyre chart is one scroll below */}
        <div className="contents lg:col-span-5 lg:flex lg:min-h-0 lg:flex-col lg:gap-3 lg:overflow-y-auto xl:col-span-4">
          <Panel className="order-2 flex min-w-0 flex-col gap-2 p-3 lg:h-[calc(100%-3.5rem)] lg:shrink-0 lg:overflow-hidden lg:[@media(min-height:850px)]:h-auto lg:[@media(min-height:850px)]:min-h-0 lg:[@media(min-height:850px)]:flex-1 lg:[@media(min-height:850px)]:shrink">
            <ResultTitle hypothetical={scenario !== null} chip={chip} />
            {scenario ? (
              <div className={outdated ? 'opacity-50' : ''}>
                <Headline scenario={scenario} />
              </div>
            ) : (
              analysis.supported && status === 'actual' && <p className={HEADING}>Change a strategy to see how the order shifts.</p>
            )}
            <div className={`flex flex-col gap-1 lg:min-h-0 lg:flex-1 ${outdated ? 'opacity-50' : ''}`}>
              <ResultList analysis={analysis} scenario={scenario} focused={focused} onFocus={setFocused} />
            </div>
          </Panel>
          <Panel className="order-4 flex min-w-0 flex-col gap-1.5 p-3 lg:h-64 lg:shrink-0 lg:overflow-y-auto">
            <DegradationChart analysis={analysis} />
          </Panel>
        </div>
      </div>
    </>
  );
}
