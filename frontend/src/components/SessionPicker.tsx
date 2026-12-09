import React, { memo } from 'react';
import { Radio } from 'lucide-react';
import { Session } from '../types/f1';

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
      <span className="text-[10px] font-mono uppercase tracking-wider text-zinc-500">
        Qualifying session
      </span>
      <div className="relative flex items-center bg-white/[0.04] px-3 py-1.5 rounded-xl border border-white/[0.08] hover:border-white/[0.15] transition-colors min-w-0">
        <Radio size={13} className="text-red-500 mr-2 shrink-0" aria-hidden="true" />
        <select
          aria-label="Qualifying session"
          className="bg-transparent text-xs font-bold text-white focus:outline-none focus-visible:ring-2 focus-visible:ring-red-400 rounded cursor-pointer pr-3 font-sans min-w-0 max-w-full"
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
