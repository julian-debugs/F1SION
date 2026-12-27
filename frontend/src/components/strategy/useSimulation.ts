import { useCallback, useEffect, useRef, useState } from 'react';
import { StrategyChange, StrategySimulation } from '../../types/f1';
import { simulateStrategy } from '../../services/api';

const DEBOUNCE_MS = 250;

export interface SimulationState {
  /** Last valid hypothetical result; null while the strategies are the real ones */
  scenario: StrategySimulation | null;
  /** current: scenario matches the editor. Otherwise it is missing or outdated. */
  status: 'actual' | 'pending' | 'current' | 'refused';
  /** Why the current strategies were refused or could not be simulated */
  message: string | null;
  retry: () => void;
}

/**
 * Simulates the given changes, debounced. Superseded requests are aborted and
 * every answer is stored with the request it belongs to, so a stale one can
 * never be shown as current. Mount once per race (keyed by session).
 */
export function useSimulation(sessionKey: number, changes: StrategyChange[]): SimulationState {
  const key = changes.length ? JSON.stringify(changes) : '';
  const [last, setLast] = useState<{ key: string; data: StrategySimulation } | null>(null);
  const [failure, setFailure] = useState<{ key: string; message: string } | null>(null);
  const [attempt, setAttempt] = useState(0);
  const lastKey = useRef<string | null>(null);

  useEffect(() => {
    setFailure(null);
    if (!key) {
      lastKey.current = null;
      setLast(null);
      return;
    }
    if (lastKey.current === key) return;
    const controller = new AbortController();
    const timer = setTimeout(() => {
      simulateStrategy(sessionKey, JSON.parse(key) as StrategyChange[], controller.signal)
        .then((data) => {
          if (controller.signal.aborted) return;
          lastKey.current = key;
          setLast({ key, data });
        })
        .catch((e: Error) => {
          if (!controller.signal.aborted) setFailure({ key, message: e.message });
        });
    }, DEBOUNCE_MS);
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [sessionKey, key, attempt]);

  const retry = useCallback(() => setAttempt((n) => n + 1), []);
  const refused = key !== '' && failure?.key === key;
  return {
    scenario: key ? (last?.data ?? null) : null,
    status: !key ? 'actual' : last?.key === key ? 'current' : refused ? 'refused' : 'pending',
    message: refused ? failure.message : null,
    retry,
  };
}
