import React, { useCallback, useEffect, useRef, useState } from 'react';
import { Header } from './components/Header';
import { CircuitMap } from './components/CircuitMap';
import { Leaderboard } from './components/Leaderboard';
import { PredictionsPanel } from './components/PredictionsPanel';
import {
  fetchHealth,
  fetchDriverLap,
  fetchDrivers,
  fetchFastestLapPerDriver,
  fetchSessions,
  fetchTrackLayout,
  fetchDriverTrajectory,
  shutdownServer,
} from './services/api';
import { formatGap, formatTimeMMSS } from './utils/driver';
import { Driver, DriverLap, DriverTrajectory, Session, TrackLayout } from './types/f1';
import { ChevronRight, Power, CheckCircle, AlertTriangle } from 'lucide-react';

/** Metric card contents: label, number and what it refers to.
 *  Typography matched to the Predictions tab (bigger, high-contrast). */
function Stat({ label, value, note }: { label: string; value: React.ReactNode; note?: React.ReactNode }) {
  return (
    <div className="flex flex-col p-4 rounded-2xl border border-white/[0.08] bg-white/[0.03] backdrop-blur-xl">
      <span className="text-[11px] font-mono text-zinc-400 uppercase tracking-wider block">{label}</span>
      <span className="text-2xl font-mono font-black text-white leading-tight mt-1">{value}</span>
      {note && (
        <span className="text-xs font-mono text-zinc-400 mt-1">{note}</span>
      )}
    </div>
  );
}

/** Subtle cursor-following livery glow — tuned down from the original */
function CursorGlow({ color }: { color: string }) {
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const move = (e: MouseEvent) => {
      el.style.transform = `translate(${e.clientX}px, ${e.clientY}px) translate(-50%, -50%)`;
    };
    window.addEventListener('mousemove', move, { passive: true });
    return () => window.removeEventListener('mousemove', move);
  }, []);

  return (
    <div
      ref={ref}
      aria-hidden
      className="pointer-events-none fixed left-0 top-0 z-[4] h-[380px] w-[380px] rounded-full mix-blend-screen"
      style={{
        // Solid team colour revealed through an alpha mask — identical
        // falloff to the previous radial gradient, but background-color
        // interpolates, so livery changes fade smoothly (gradients can't)
        backgroundColor: color,
        WebkitMaskImage:
          'radial-gradient(circle, rgba(0,0,0,0.25) 0%, rgba(0,0,0,0.086) 32%, transparent 62%)',
        maskImage:
          'radial-gradient(circle, rgba(0,0,0,0.25) 0%, rgba(0,0,0,0.086) 32%, transparent 62%)',
        transition: 'background-color 700ms ease',
        willChange: 'transform',
        opacity: 0.75,
      }}
    />
  );
}

export const App: React.FC = () => {
  const [sessions, setSessions] = useState<Session[]>([]);
  const [selectedSession, setSelectedSession] = useState<Session | null>(null);
  const [layout, setLayout] = useState<TrackLayout | null>(null);
  const [drivers, setDrivers] = useState<Driver[]>([]);
  const [selectedDriver, setSelectedDriver] = useState<Driver | null>(null);
  const [driverLap, setDriverLap] = useState<DriverLap | null>(null);
  const [trajectory, setTrajectory] = useState<DriverTrajectory | null>(null);
  const [fastestLaps, setFastestLaps] = useState<Map<number, number>>(new Map());
  const [activeTab, setActiveTab] = useState<string>('qualifying');
  // Team colour of the driver currently picked in the Predictions tab —
  // the ambient livery follows it while that tab is open
  const [predictionLiveryColor, setPredictionLiveryColor] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [showShutdownModal, setShowShutdownModal] = useState<boolean>(false);
  const [isShutDown, setIsShutDown] = useState<boolean>(false);
  const [shutdownEnabled, setShutdownEnabled] = useState<boolean>(false);
  const [shutdownError, setShutdownError] = useState<string | null>(null);
  const [isShuttingDown, setIsShuttingDown] = useState<boolean>(false);
  const cancelShutdownRef = useRef<HTMLButtonElement>(null);

  // 0. Ask the backend whether the STOP action is available (only when
  // started via ./run_dev.sh). Any failure means "not enabled".
  useEffect(() => {
    // Retries with backoff (1s, 2s, 4s, 8s) in case the backend is still
    // starting; stops on first success, timers are cleared on unmount.
    const MAX_ATTEMPTS = 5;
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const attempt = (n: number) => {
      fetchHealth()
        .then((h) => { if (!cancelled) setShutdownEnabled(h.shutdown_enabled === true); })
        .catch(() => {
          if (cancelled) return;
          setShutdownEnabled(false);
          if (n + 1 < MAX_ATTEMPTS) {
            timer = setTimeout(() => attempt(n + 1), 1000 * 2 ** n);
          }
        });
    };
    attempt(0);
    return () => {
      cancelled = true;
      if (timer !== undefined) clearTimeout(timer);
    };
  }, []);

  // 1. Initial load: fetch 2026 Qualifying sessions only
  useEffect(() => {
    async function loadInitialData() {
      try {
        // Fetch only 2026 sessions
        const sessions2026 = await fetchSessions(2026, 'Qualifying');
        
        // Filter out sessions that haven't happened yet (date_start > now)
        const now = new Date();
        const pastSessions = sessions2026.filter(s => {
          const sessionDate = new Date(s.date_start);
          return sessionDate <= now;
        });
        
        // Sort by date (newest first)
        const sortedSessions = pastSessions
          .sort((a, b) => b.date_start.localeCompare(a.date_start));
        
        setSessions(sortedSessions);

        // Select most recent past session by default
        const initial = sortedSessions[0] || null;
        if (initial) {
          setSelectedSession(initial);
        }
      } catch (err: unknown) {
        const message = err instanceof Error ? err.message : 'Failed to connect to F1SION backend';
        setError(message);
      }
    }

    loadInitialData();
  }, []);

  // 2. When session changes: load track + drivers, then auto-select fastest driver.
  // Backend calls OpenF1 which rate-limits (429) during rapid session
  // switches — retry the whole load a couple of times before surfacing an
  // error. Cancelled on session change so late retries never clobber state.
  useEffect(() => {
    if (!selectedSession) return;

    const currentKey = selectedSession.session_key;
    let cancelled = false;

    async function loadSessionDetails(triesRemaining: number) {
      try {
        if (cancelled) return;
        setLayout(null);
        setDriverLap(null);
        setTrajectory(null);
        setError(null);

        // Fetch track, drivers and fastest-lap data in parallel
        const [trackData, driverList, fastestLaps] = await Promise.all([
          fetchTrackLayout(currentKey),
          fetchDrivers(currentKey),
          fetchFastestLapPerDriver(currentKey),
        ]);
        if (cancelled) return;

        setLayout(trackData);
        
        // Sort drivers by fastest lap time (slowest to fastest, then reverse for descending)
        const driversWithTimes = driverList.map(driver => ({
          driver,
          lapTime: fastestLaps.get(driver.driver_number) || Infinity
        }));
        
        // Sort by lap time ascending (fastest first), but we want fastest at top
        // So we sort by lapTime ascending, then reverse to get fastest first
        const sortedDrivers = driversWithTimes
          .sort((a, b) => a.lapTime - b.lapTime)
          .map(item => item.driver);
        
        setDrivers(sortedDrivers);
        setFastestLaps(fastestLaps);

        if (sortedDrivers.length > 0) {
          // Auto-select the driver with the fastest lap time for all sessions
          // This ensures autoplay always shows the quickest driver
          setSelectedDriver(sortedDrivers[0]);
        }
      } catch (err: unknown) {
        if (cancelled) return;
        const message = err instanceof Error ? err.message : 'Error loading session telemetry';
        if (triesRemaining > 0) {
          setTimeout(() => loadSessionDetails(triesRemaining - 1), 1500);
        } else {
          setError(message);
        }
      }
    }

    loadSessionDetails(2);

    return () => {
      cancelled = true;
    };
  }, [selectedSession]);

  // 3. When driver changes: load driver-specific fastest lap telemetry
  useEffect(() => {
    if (!selectedSession || !selectedDriver) return;

    async function loadDriverTelemetry() {
      try {
        // Fetch lap timings and real timestamped trajectory in parallel;
        // trajectory may legitimately be missing (no telemetry) - fall back
        const [lapRes, trajRes] = await Promise.allSettled([
          fetchDriverLap(selectedSession!.session_key, selectedDriver!.driver_number),
          fetchDriverTrajectory(selectedSession!.session_key, selectedDriver!.driver_number),
        ]);
        setDriverLap(lapRes.status === 'fulfilled' ? lapRes.value : null);
        setTrajectory(trajRes.status === 'fulfilled' ? trajRes.value : null);
      } catch {
        setDriverLap(null);
        setTrajectory(null);
      }
    }

    loadDriverTelemetry();
  }, [selectedSession, selectedDriver]);

  const activeLiveryColor =
    (activeTab === 'predictions' ? predictionLiveryColor : null) ||
    selectedDriver?.team_colour ||
    '#E10600';

  // Stable callback so the memoised PredictionsPanel never re-renders
  // just because the App shell re-rendered
  const handlePredictionColorChange = useCallback((color: string) => {
    setPredictionLiveryColor(color || null);
  }, []);

  const closeShutdownModal = useCallback(() => {
    setShowShutdownModal(false);
    setShutdownError(null);
  }, []);

  const openShutdownModal = useCallback(() => {
    setShutdownError(null);
    setShowShutdownModal(true);
  }, []);

  const handleConfirmShutdown = async () => {
    if (isShuttingDown) return;
    setIsShuttingDown(true);
    setShutdownError(null);
    try {
      await shutdownServer();
      setShowShutdownModal(false);
      setIsShutDown(true);
    } catch (err: unknown) {
      // Keep the modal open and show why the server refused
      setShutdownError(err instanceof Error ? err.message : 'Shutdown failed');
    } finally {
      setIsShuttingDown(false);
    }
  };

  // Modal: focus Cancel (the safe action) on open, Escape closes
  useEffect(() => {
    if (!showShutdownModal) return;
    cancelShutdownRef.current?.focus();
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') closeShutdownModal();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [showShutdownModal, closeShutdownModal]);

  if (isShutDown) {
    return (
      <div className="h-screen w-screen flex items-center justify-center bg-[#07080B] text-white p-6 selection:bg-red-600">
        <div className="max-w-md w-full p-8 rounded-2xl border border-white/[0.08] bg-black/60 backdrop-blur-2xl text-center space-y-4 shadow-2xl">
          <div className="h-14 w-14 rounded-2xl bg-emerald-500/10 border border-emerald-500/30 text-emerald-400 flex items-center justify-center mx-auto">
            <CheckCircle size={28} />
          </div>
          <h2 className="text-xl font-black tracking-wider text-white uppercase">
            F1SION Stopped
          </h2>
          <p className="text-xs text-zinc-400 leading-relaxed font-mono">
            The backend and frontend dev servers have been stopped.
          </p>
          <div className="p-3 rounded-xl bg-white/[0.02] border border-white/[0.06] text-left text-[11px] font-mono text-zinc-300 space-y-1">
            <div className="text-zinc-500">To start F1SION again:</div>
            <div className="text-red-400 font-bold">$ ./run_dev.sh</div>
            <div className="text-[10px] text-zinc-400 pt-1">
              Run it from the project folder, then reload this page.
            </div>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="relative h-screen w-screen flex flex-col bg-[#07080B] text-white overflow-hidden selection:bg-red-600 selection:text-white">
      <CursorGlow color={activeLiveryColor} />

      {/* Drifting team-colour ambient blooms */}
      <div className="pointer-events-none absolute inset-0 overflow-hidden">
        <div className="livery-orb livery-orb-a" style={{ backgroundColor: activeLiveryColor }} />
        <div className="livery-orb livery-orb-b" style={{ backgroundColor: activeLiveryColor }} />
        <div className="livery-orb livery-orb-c" style={{ backgroundColor: activeLiveryColor }} />
      </div>

      {/* Global Command Header */}
      <Header
        sessions={sessions}
        selectedSession={selectedSession}
        onSelectSession={setSelectedSession}
        year={selectedSession?.year || 2026}
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        shutdownEnabled={shutdownEnabled}
        onShutdownRequest={openShutdownModal}
      />

      {/* Error notification banner */}
      {error && (
        <div className="mx-6 mt-3 px-4 py-2 rounded-xl bg-red-950/70 border border-red-500/50 text-red-200 text-xs flex items-center justify-between z-40 backdrop-blur-md">
          <span className="flex items-center gap-2">
            <AlertTriangle size={14} className="shrink-0" />
            {error}
          </span>
          <button
            onClick={() => setError(null)}
            className="text-[11px] font-mono underline hover:text-white"
          >
            DISMISS
          </button>
        </div>
      )}

      {/* Main Viewport: tab-switched between Qualifying Analysis & Predictions */}
      <main className="flex-1 flex flex-col p-4 md:p-6 overflow-hidden gap-4">
        {activeTab === 'predictions' ? (
          <PredictionsPanel onActiveColorChange={handlePredictionColorChange} />
        ) : (
        <>
        {/* Quick Metrics Ribbon */}
        <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
          <Stat
            label="CIRCUIT"
            value={selectedSession ? selectedSession.circuit_short_name : '...'}
            note={selectedSession
              ? new Date(selectedSession.date_start).toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric' })
              : undefined}
          />

          <Stat
            label="SESSION POLE"
            value={layout?.lap_duration ? formatTimeMMSS(layout.lap_duration) : '--.---'}
            note={
              drivers[0]
                ? `${drivers[0].name_acronym} · ${drivers[0].team_name}`
                : undefined
            }
          />

          <Stat
            label={selectedDriver ? `${selectedDriver.name_acronym} LAP` : 'ACTIVE DRIVER LAP'}
            value={driverLap?.lap_duration ? formatTimeMMSS(driverLap.lap_duration) : 'CALCULATING...'}
            note={
              driverLap?.lap_duration && layout?.lap_duration
                ? driverLap.lap_duration - (layout.lap_duration ?? 0) <= 0.0005
                  ? 'Pole lap'
                  : `${formatGap(driverLap.lap_duration - layout.lap_duration)} to pole`
                : undefined
            }
          />
        </div>

        {/* Primary Workspace: ~65/35 split — wider circuit, leaner leaderboard */}
        <div className="flex-1 grid grid-cols-1 lg:grid-cols-12 gap-4 min-h-0">
          {/* Left 8 cols: Circuit Map & Telemetry Canvas */}
          <div className="lg:col-span-8 h-full flex flex-col min-h-0">
            <CircuitMap
              layout={layout}
              selectedDriver={selectedDriver}
              driverLap={driverLap}
              trajectory={trajectory}
              circuitName={selectedSession?.circuit_short_name}
              countryName={selectedSession?.country_name}
              error={error}
            />
          </div>

          {/* Right 4 cols: Driver Leaderboard */}
          <div className="lg:col-span-4 h-full flex flex-col min-h-0">
            <Leaderboard
              drivers={drivers}
              selectedDriver={selectedDriver}
              driverLaps={fastestLaps}
              driverLap={driverLap}
              onSelectDriver={setSelectedDriver}
            />
          </div>
        </div>
        </>
        )}
      </main>

      {/* Keep activeTab wired even though other tabs are locked */}
      {activeTab !== 'qualifying' && (
        <div className="hidden">
          <ChevronRight />
        </div>
      )}

      {/* Shutdown Confirmation Modal */}
      {showShutdownModal && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 backdrop-blur-md p-4">
          <div
            role="alertdialog"
            aria-modal="true"
            aria-labelledby="shutdown-title"
            className="max-w-sm w-full p-6 rounded-2xl border border-red-500/30 bg-[#0F1117] text-center space-y-4 shadow-[0_16px_50px_rgba(0,0,0,0.9)]"
            style={{ animation: 'fadeInScale 150ms ease-out' }}
          >
            <div className="h-12 w-12 rounded-2xl bg-red-600/20 text-red-500 flex items-center justify-center mx-auto border border-red-500/40">
              <AlertTriangle size={24} />
            </div>
            <div>
              <h3 id="shutdown-title" className="text-base font-bold text-white uppercase tracking-wider">
                Shut Down F1SION?
              </h3>
              <p className="text-xs text-zinc-400 mt-1 font-mono">
                This stops the backend and the frontend dev server. Restart with ./run_dev.sh.
              </p>
              {shutdownError && (
                <p role="alert" className="text-xs text-red-300 mt-2 font-mono break-words">
                  Shutdown failed: {shutdownError}
                </p>
              )}
            </div>
            <div className="flex items-center gap-3 pt-2">
              <button
                ref={cancelShutdownRef}
                onClick={closeShutdownModal}
                className="flex-1 py-2 rounded-xl bg-white/[0.06] hover:bg-white/[0.12] text-zinc-300 hover:text-white text-xs font-bold transition-all"
              >
                Cancel
              </button>
              <button
                onClick={handleConfirmShutdown}
                disabled={isShuttingDown}
                className="flex-1 py-2 disabled:opacity-60 disabled:cursor-wait rounded-xl bg-red-600 hover:bg-red-500 text-white text-xs font-bold transition-all shadow-[0_0_15px_rgba(225,6,0,0.4)] flex items-center justify-center gap-1.5"
              >
                <Power size={13} />
                <span>{isShuttingDown ? 'Stopping…' : 'Shut Down'}</span>
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
