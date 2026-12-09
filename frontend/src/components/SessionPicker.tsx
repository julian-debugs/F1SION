import React, { memo } from 'react';
import { Radio } from 'lucide-react';
import { Session } from '../types/f1';
import { ICON, T_TITLE } from './detailStyles';

interface SessionPickerProps {
  sessions: Session[];
  selectedSession: Session | null;
  onSelectSession: (session: Session) => void;
}

/** Qualifying-session selector; lives inside the Qualifying tab only. */
export const SessionPicker: React.FC<SessionPickerProps> = memo(function SessionPicker({
  sessions,
  selectedSession,
  onSelectSession,
}) {
  return (
    <div className="flex items-center justify-between gap-3">
      <span className={T_TITLE}>
        Qualifying session
      </span>
      <div className="glass-control relative flex items-center px-3 py-1.5 rounded-xl min-w-0">
        <Radio size={ICON.sm} className="text-zinc-400 mr-2 shrink-0" aria-hidden="true" />
        <select
          aria-label="Qualifying session"
          className="bg-transparent text-body font-semibold text-white focus:outline-none focus-visible:ring-2 focus-visible:ring-white/40 rounded cursor-pointer pr-3 font-sans min-w-0 max-w-full"
          value={selectedSession?.session_key || ''}
          onChange={(e) => {
            const targetKey = Number(e.target.value);
            const found = sessions.find((s) => s.session_key === targetKey);
            if (found) onSelectSession(found);
          }}
        >
          {sessions.map((s) => (
            <option key={s.session_key} value={s.session_key} className="bg-zinc-950 text-white font-sans py-1">
              {s.country_name} ({s.circuit_short_name}) - {s.session_name}
            </option>
          ))}
        </select>
      </div>
    </div>
  );
});
