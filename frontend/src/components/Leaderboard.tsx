import React, { memo, useMemo } from 'react';
import { Driver, DriverLap } from '../types/f1';
import { Trophy, ChevronRight, Timer } from 'lucide-react';
import { cleanHeadshotUrl, buildStandings, formatDriverName, formatGap, formatPosition, formatTimeMMSS } from '../utils/driver';

interface LeaderboardProps {
  drivers: Driver[];
  selectedDriver: Driver | null;
  driverLaps: Map<number, number>;
  driverLap: DriverLap | null;
  onSelectDriver: (driver: Driver) => void;
}

// Memoised: App re-renders (e.g. modal state) must not re-render every row
export const Leaderboard: React.FC<LeaderboardProps> = memo(function Leaderboard({
  drivers,
  selectedDriver,
  driverLaps,
  driverLap,
  onSelectDriver,
}) {
  // Position comes from the API (never the list index); drivers with no
  // result/time get null -> "—" and sort last
  const standings = useMemo(() => buildStandings(drivers, driverLaps), [drivers, driverLaps]);
  const classifiedCount = standings.filter((r) => r.classified).length;
  // Pole reference = lap of the first classified driver
  const poleTime = standings.find((r) => r.position === 1)?.lapTime;

  return (
    <div className="flex flex-col h-full overflow-hidden rounded-2xl border border-white/[0.08] bg-gradient-to-b from-white/[0.03] to-black/60 shadow-[0_16px_40px_rgba(0,0,0,0.5)] backdrop-blur-2xl">
      {/* Header */}
      <div className="flex items-center justify-between border-b border-white/[0.06] px-5 py-4 bg-white/[0.02]">
        <div className="flex items-center gap-2.5">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-yellow-500/20 text-yellow-400 border border-yellow-500/30">
            <Trophy size={16} />
          </div>
          <div>
            <h3 className="text-base font-extrabold tracking-wider text-white uppercase">
              Fastest Laps
            </h3>
            <p className="text-[11px] font-mono text-zinc-400">
              {classifiedCount} Drivers Classified
            </p>
          </div>
        </div>
      </div>

      {/* Driver List */}
      <div className="flex-1 overflow-y-auto p-3 space-y-1.5 custom-scrollbar">
        {standings.map(({ driver, position, classified }) => {
          const isSelected = selectedDriver?.driver_number === driver.driver_number;
          const isPole = position === 1;
          const lapTime = driverLaps.get(driver.driver_number);
          const headshotUrl = cleanHeadshotUrl(driver.headshot_url, driver.driver_number);
          const fullName = formatDriverName(driver.full_name, driver.broadcast_name);

          // Timing-tower logic: P1 shows the lap time, everyone else the gap to pole
          const rowTime =
            lapTime === undefined
              ? undefined
              : isPole || poleTime === undefined
              ? formatTimeMMSS(lapTime)
              : formatGap(lapTime - poleTime);

          return (
            <button
              key={driver.driver_number}
              onClick={() => onSelectDriver(driver)}
              className={`w-full group relative flex items-center justify-between h-14 px-4 rounded-xl transition-colors duration-200 border text-left ${
                isSelected
                  ? 'bg-white/[0.08] border-white/[0.2] shadow-[0_4px_20px_rgba(0,0,0,0.4)]'
                  : 'bg-white/[0.02] border-white/[0.05] hover:bg-white/[0.05] hover:border-white/[0.12]'
              }`}
            >
              {/* Active glow accent bar */}
              <div
                className={`absolute left-0 top-1.5 bottom-1.5 w-1 rounded-full transition-all ${
                  isSelected ? 'opacity-100' : 'opacity-40 group-hover:opacity-75'
                }`}
                style={{
                  backgroundColor: driver.team_colour,
                  boxShadow: isSelected ? `0 0 12px ${driver.team_colour}` : 'none',
                }}
              />

              <div className="flex items-center gap-3 pl-1 min-w-0">
                {/* Position: real classification, "—" when the driver has none */}
                <span className={`w-9 shrink-0 text-center font-mono text-sm font-bold ${
                  isPole ? 'text-yellow-400' : 'text-zinc-300'
                }`}>
                  {formatPosition(position)}
                </span>

                {/* Driver Headshot */}
                <div className="relative h-9 w-9 rounded-lg overflow-hidden border border-white/[0.12] bg-black/40 shrink-0">
                  {headshotUrl ? (
                    <img
                      src={headshotUrl}
                      alt={driver.broadcast_name}
                      className="h-full w-full object-cover object-top scale-[1.3] origin-top"
                      onError={(e) => {
                        (e.target as HTMLImageElement).style.display = 'none';
                        // Show fallback number badge
                        const parent = (e.target as HTMLImageElement).parentElement;
                        if (parent) {
                          const fallback = document.createElement('div');
                          fallback.className = 'h-full w-full flex items-center justify-center text-[11px] font-bold text-white';
                          fallback.textContent = driver.name_acronym;
                          parent.appendChild(fallback);
                        }
                      }}
                    />
                  ) : (
                    <div
                      className="h-full w-full flex items-center justify-center text-[11px] font-bold text-white"
                      style={{ backgroundColor: `${driver.team_colour}40` }}
                    >
                      {driver.name_acronym}
                    </div>
                  )}
                </div>

                {/* Driver Name & Team */}
                <div className="min-w-0 flex-1">
                  <div className="flex items-baseline gap-2 flex-wrap">
                    {/* Acronym in Display Bold */}
                    <span className="shrink-0 text-sm tracking-wide text-white" style={{ fontFamily: 'Formula1-Display-Bold, Formula1-Bold, sans-serif' }}>
                      {driver.name_acronym}
                    </span>
                    {/* Full Name */}
                    <span className="text-sm text-zinc-200 truncate leading-tight">
                      {fullName}
                    </span>
                  </div>
                  <span className="text-[10px] font-medium text-zinc-400 truncate block leading-tight mt-0.5">
                    {driver.team_name === 'Unknown' ? 'Team unknown' : driver.team_name}
                  </span>
                </div>
              </div>

              {/* Lap Time (P1) or Gap to Pole, Chevron when no data */}
              <div className="flex items-center gap-1.5 shrink-0 ml-2">
                {rowTime !== undefined ? (
                  isSelected && driverLap?.lap_duration ? (
                    <div className="flex items-center gap-1 text-[11px] font-mono font-bold text-green-400 bg-green-500/10 px-2 py-1 rounded-lg border border-green-500/25">
                      <Timer size={11} />
                      <span>{rowTime}</span>
                    </div>
                  ) : (
                    <span className="text-sm font-mono font-bold text-zinc-100 px-1.5 py-0.5 rounded-lg">
                      {rowTime}
                    </span>
                  )
                ) : !classified ? (
                  <span className="text-[11px] font-mono text-zinc-400 px-1.5">No time</span>
                ) : (
                  <ChevronRight
                    size={14}
                    className={`text-zinc-600 transition-transform ${
                      isSelected ? 'text-white translate-x-0.5' : 'group-hover:translate-x-0.5'
                    }`}
                  />
                )}
              </div>
            </button>
          );
        })}
      </div>
    </div>
  );
});
