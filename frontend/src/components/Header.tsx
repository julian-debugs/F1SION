import React, { memo } from 'react';
import { Radio, Calendar, Watch, Activity, Power, Zap, Lock } from 'lucide-react';

interface HeaderProps {
  year: number;
  activeTab: string;
  onSelectTab: (tab: string) => void;
  /** Render the STOP button only when the backend reports shutdown_enabled */
  shutdownEnabled: boolean;
  onShutdownRequest: () => void;
}

// Memoised: only re-renders when session/tab selection actually changes
export const Header: React.FC<HeaderProps> = memo(function Header({
  year,
  activeTab,
  onSelectTab,
  shutdownEnabled,
  onShutdownRequest,
}) {
  const tabs = [
    { id: 'qualifying', label: 'QUALIFYING', icon: Activity, locked: false },
    { id: 'race', label: 'RACE', icon: Radio, locked: true, badge: 'Soon' },
    { id: 'predictions', label: 'PREDICTIONS', icon: Watch, locked: false },
  ];

  return (
    <header className="border-b border-white/[0.08] bg-black/70 backdrop-blur-2xl sticky top-0 z-50 px-6 py-3">
      <div className="flex flex-wrap items-center justify-between gap-4 md:grid md:grid-cols-[1fr_auto_1fr]">
        {/* Brand: F1SION */}
        <div className="flex items-center gap-3 md:justify-self-start">
          <div className="h-9 w-9 rounded-xl bg-gradient-to-tr from-red-600 to-red-500 flex items-center justify-center shadow-[0_0_20px_rgba(225,6,0,0.5)] border border-red-400/40">
            <Zap className="text-white" size={19} />
          </div>
          <div>
            <h1 className="text-xl font-f1-black tracking-wider uppercase flex items-center leading-none">
              <span className="text-[#E10600]">F1</span>
              <span className="text-white">SION</span>
            </h1>
            <p className="text-[10px] font-mono text-zinc-400 tracking-tight">
              Beyond the race, <span className="text-zinc-200">into the data</span>
            </p>
          </div>
        </div>

        {/* Navigation Tabs Bar */}
        <nav className="flex items-center gap-1 bg-white/[0.04] p-1 rounded-xl border border-white/[0.06] backdrop-blur-md">
          {tabs.map((tab) => {
            const Icon = tab.icon;
            const isCurrent = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                onClick={() => !tab.locked && onSelectTab(tab.id)}
                disabled={tab.locked}
                title={tab.locked ? 'Coming soon — not yet available' : undefined}
                aria-disabled={tab.locked}
                className={`relative flex items-center gap-2 px-3.5 py-1.5 rounded-lg text-xs font-bold transition-all duration-200 select-none ${
                  isCurrent
                    ? 'bg-red-600 text-white shadow-[0_2px_12px_rgba(225,6,0,0.4)]'
                    : tab.locked
                    ? 'text-zinc-600 cursor-not-allowed opacity-40'
                    : 'text-zinc-400 hover:text-white hover:bg-white/[0.04]'
                }`}
              >
                {tab.locked ? <Lock size={12} className="shrink-0" /> : <Icon size={13} className="shrink-0" />}
                <span className="tracking-wide">{tab.label}</span>
                {tab.badge && (
                  <span className="text-[9px] px-1.5 py-px rounded font-mono bg-white/[0.06] text-zinc-600">
                    {tab.badge}
                  </span>
                )}
              </button>
            );
          })}
        </nav>

        {/* Season badge & STOP — the tab bar stays centred regardless of what sits here */}
        <div className="flex items-center gap-2.5 md:justify-self-end">
          <div className="hidden sm:flex items-center gap-1.5 bg-white/[0.04] px-3 py-1.5 rounded-xl border border-white/[0.06] text-xs font-mono text-zinc-300">
            <Calendar size={13} className="text-zinc-400" />
            <span>SEASON {year}</span>
          </div>

          {/* Clean Shutdown / Power Button: only when started via ./run_dev.sh */}
          {shutdownEnabled && (
            <button
              onClick={onShutdownRequest}
              title="Stop the F1SION dev session (backend and frontend)"
              aria-label="Stop F1SION dev session"
              className="flex items-center gap-1.5 px-3 py-1.5 rounded-xl border border-red-500/30 bg-red-600/10 hover:bg-red-600 text-red-400 hover:text-white transition-all shadow-sm hover:shadow-[0_0_15px_rgba(239,68,68,0.5)] active:scale-95 text-xs font-bold font-mono focus:outline-none focus-visible:ring-2 focus-visible:ring-red-400"
            >
              <Power size={13} aria-hidden />
              <span className="hidden md:inline">STOP</span>
            </button>
          )}
        </div>
      </div>
    </header>
  );
});
