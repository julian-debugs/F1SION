import { useCallback, useEffect, useState } from 'react';

/**
 * Real-time replay clock in lap seconds. `time` is null while nothing is
 * replayed (the full laps are shown).
 */
export function usePlayback(duration: number) {
  const [time, setTime] = useState<number | null>(null);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);

  useEffect(() => {
    if (!playing) return;
    let last = performance.now();
    let frame = requestAnimationFrame(function tick(now) {
      const step = (Math.max(0, now - last) / 1000) * speed;
      last = now;
      setTime((t) => Math.min(duration, (t ?? 0) + step));
      frame = requestAnimationFrame(tick);
    });
    return () => cancelAnimationFrame(frame);
  }, [playing, speed, duration]);

  useEffect(() => {
    if (time !== null && time >= duration) setPlaying(false);
  }, [time, duration]);

  const toggle = useCallback(() => {
    if (!playing && (time === null || time >= duration)) setTime(0);
    setPlaying(!playing);
  }, [playing, time, duration]);

  const stop = useCallback(() => {
    setPlaying(false);
    setTime(null);
  }, []);

  return { time, playing, speed, setSpeed, toggle, stop };
}
