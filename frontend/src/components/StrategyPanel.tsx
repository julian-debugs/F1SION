import React, { useEffect, useState } from 'react';
import { AlertTriangle, Flag } from 'lucide-react';
import { Session, StrategyAnalysis } from '../types/f1';
import { fetchSessions, fetchStrategyRace } from '../services/api';
import { finishedRaces } from '../utils/strategy';
import { StrategyWorkspace } from './strategy/StrategyWorkspace';
import { BUTTON, FOCUS } from './strategy/shared';
import { Panel } from './ui/Panel';
import { ERROR_BOX, ICON, T_BODY } from './detailStyles';

const STRATEGY_YEAR = 2026;

type Loaded = { key: number; data?: StrategyAnalysis; error?: string };

/** Strategy tab: what-if tyre and pit-stop scenarios on finished races. */
export const StrategyPanel: React.FC = () => {
  const [races, setRaces] = useState<Session[] | null>(null);
  const [sessionKey, setSessionKey] = useState<number | null>(null);
  const [loaded, setLoaded] = useState<Loaded | null>(null);
  const [listError, setListError] = useState<string | null>(null);
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    let cancelled = false;
    setListError(null);
    fetchSessions(STRATEGY_YEAR, 'Race')
      .then((sessions) => {
        if (cancelled) return;
        const finished = finishedRaces(sessions, new Date());
        setRaces(finished);
        setSessionKey((k) => k ?? finished[0]?.session_key ?? null);
      })
      .catch((e: Error) => !cancelled && setListError(e.message));
    return () => {
      cancelled = true;
    };
  }, [attempt]);

  useEffect(() => {
    if (sessionKey === null) return;
    let cancelled = false;
    setLoaded(null);
    fetchStrategyRace(sessionKey)
      .then((data) => !cancelled && setLoaded({ key: sessionKey, data }))
      .catch((e: Error) => !cancelled && setLoaded({ key: sessionKey, error: e.message }));
    return () => {
      cancelled = true;
    };
  }, [sessionKey, attempt]);

  // Never show the analysis of a race that is no longer selected
  const current = loaded?.key === sessionKey ? loaded : null;
  const error = listError ?? current?.error;

  const picker = (
    <label className="glass-control flex min-w-0 max-w-full items-center gap-2 rounded-lg px-2.5 py-1">
      <Flag size={ICON.sm} className="shrink-0 text-zinc-400" aria-hidden />
      <span className="sr-only">Race</span>
      <select
        className={`min-w-0 max-w-full cursor-pointer rounded bg-transparent pr-2 text-body font-semibold text-white ${FOCUS}`}
        value={sessionKey ?? ''}
        onChange={(e) => setSessionKey(Number(e.target.value))}
      >
        {races?.map((s) => (
          <option key={s.session_key} value={s.session_key} className="bg-zinc-950 text-white">
            {s.country_name} ({s.circuit_short_name}) ·{' '}
            {new Date(s.date_start).toLocaleDateString('en-GB', { day: 'numeric', month: 'short' })}
          </option>
        ))}
      </select>
    </label>
  );

  if (current?.data) return <StrategyWorkspace key={current.key} analysis={current.data} picker={picker} />;

  return (
    <>
      <Panel className="flex flex-wrap items-center gap-3 px-3 py-1.5">{picker}</Panel>
      {error ? (
        <div role="alert" className={`${ERROR_BOX} flex flex-wrap items-center gap-2 px-4 py-3 text-body`}>
          <AlertTriangle size={ICON.md} className="shrink-0" aria-hidden />
          <span className="min-w-0 flex-1 break-words">{error}</span>
          <button type="button" className={BUTTON} onClick={() => setAttempt((n) => n + 1)}>
            Retry
          </button>
        </div>
      ) : (
        <p role="status" className={T_BODY}>
          {races?.length === 0 ? `No finished ${STRATEGY_YEAR} race yet.` : 'Analysing the race… the first load of a race can take a while.'}
        </p>
      )}
    </>
  );
};
