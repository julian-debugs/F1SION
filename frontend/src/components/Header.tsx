import React, { memo } from 'react';
import { Radio, Calendar, Watch, Activity, Power, Lock, GitCompareArrows, History, Route } from 'lucide-react';
import { ICON } from './detailStyles';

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
    { id: 'compare', label: 'COMPARE', icon: GitCompareArrows, locked: false },
    { id: 'review', label: 'REVIEW', icon: History, locked: false },
    { id: 'strategy', label: 'STRATEGY', icon: Route, locked: false },
    { id: 'race', label: 'RACE', icon: Radio, locked: true, badge: 'Soon' },
    { id: 'predictions', label: 'PREDICTIONS', icon: Watch, locked: false },
  ];

  return (
    <header className="glass-bar sticky top-0 z-50 px-6 py-3">
      <div className="flex flex-wrap items-center justify-between gap-4 xl:grid xl:grid-cols-[1fr_auto_1fr]">
        {/* Brand: F1SION */}
        <div className="flex items-center gap-3 xl:justify-self-start">
          <img src="/logo.svg" alt="" className="h-10 w-10" />
          <div>
            <h1 className="font-wordmark text-[22px] leading-[17px] flex items-center">
              <span className="text-f1-red">F1</span>
              <span className="text-white">SION</span>
            </h1>
            <p className="mt-[3px] text-[11px] leading-[12px] text-zinc-400 whitespace-nowrap">
              Beyond the race, <span className="text-zinc-200">into the data</span>
            </p>
          </div>
        </div>

        {/* Navigation Tabs Bar */}
        {/* Below xl the six tabs get their own row; the auto margins centre them without clipping */}
        <nav className="glass-control order-last flex w-full max-w-full items-center gap-1 overflow-x-auto p-1 rounded-xl xl:order-none xl:w-auto [&>:first-child]:ml-auto [&>:last-child]:mr-auto">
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
                className={`relative flex items-center gap-2 px-3.5 py-1.5 rounded-lg text-body font-semibold transition-colors duration-200 select-none focus:outline-none focus-visible:ring-2 focus-visible:ring-white/40 ${
                  isCurrent
                    ? 'bg-f1-red text-white'
                    : tab.locked
                    ? 'text-zinc-500 cursor-not-allowed opacity-60'
                    : 'text-zinc-400 hover:text-white hover:bg-white/[0.08]'
                }`}
              >
                {tab.locked ? <Lock size={ICON.sm} className="shrink-0" /> : <Icon size={ICON.md} className="shrink-0" />}
                <span>{tab.label}</span>
                {tab.badge && (
                  <span className="text-caption px-1.5 rounded bg-white/[0.08] text-zinc-300">
                    {tab.badge}
                  </span>
                )}
              </button>
            );
          })}
        </nav>

        {/* Season badge & STOP — the tab bar stays centred regardless of what sits here */}
        <div className="flex items-center gap-2.5 xl:justify-self-end">
          <div className="glass-control hidden sm:flex items-center gap-1.5 px-3 py-1.5 rounded-xl text-body font-medium text-zinc-300">
            <Calendar size={ICON.sm} className="text-zinc-400" />
            <span>Season <span className="font-mono tabular-nums">{year}</span></span>
          </div>

          {/* Clean Shutdown / Power Button: only when started via ./run_dev.sh */}
          {shutdownEnabled && (
            <button
              onClick={onShutdownRequest}
              title="Stop the F1SION dev session (backend and frontend)"
              aria-label="Stop F1SION dev session"
              className="glass-control flex items-center gap-1.5 px-3 py-1.5 rounded-xl text-body font-semibold text-zinc-200 transition-colors hover:text-red-300 focus:outline-none focus-visible:ring-2 focus-visible:ring-white/40">
              <Power size={ICON.sm} aria-hidden />
              <span className="hidden md:inline">STOP</span>
            </button>
          )}
        </div>
      </div>
    </header>
  );
});
