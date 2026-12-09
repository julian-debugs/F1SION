#!/usr/bin/env bash
# F1SION Process Terminator
# Stops only the processes recorded in .run/f1sion.pid by run_dev.sh, and only
# if each live PID still matches its recorded start time (PID-reuse safe).

cd "$(dirname "$0")"
PIDFILE=".run/f1sion.pid"

echo "🏁 Stopping F1SION processes..."

if [ ! -f "$PIDFILE" ]; then
  echo "   • Nothing to stop: no F1SION session recorded (start one with ./run_dev.sh)."
  exit 0
fi

pf_get() { sed -n "s/^$1=//p" "$PIDFILE" | head -n1; }
proc_start() { ps -o lstart= -p "$1" 2>/dev/null | sed 's/^ *//;s/ *$//'; }
is_ours() { [ -n "$1" ] && [ -n "$2" ] && [ "$(proc_start "$1")" = "$2" ]; }

SUP="$(pf_get supervisor)";  SUP_T="$(pf_get supervisor_start)"
BACK="$(pf_get backend)";    BACK_T="$(pf_get backend_start)"
FRONT="$(pf_get frontend)";  FRONT_T="$(pf_get frontend_start)"

# "alive" here means: alive AND identity matches the record.
sup_alive()   { is_ours "$SUP" "$SUP_T"; }
back_alive()  { is_ours "$BACK" "$BACK_T"; }
front_alive() { is_ours "$FRONT" "$FRONT_T"; }

drop_record() {
  rm -f "$PIDFILE" .run/start.lock/owner
  rmdir .run/start.lock 2>/dev/null
  return 0
}

if ! sup_alive && ! back_alive && ! front_alive; then
  echo "   • Nothing is running: recorded PIDs are gone or were reused by other processes."
  echo "     Stale pidfile removed; no signals were sent."
  drop_record
  exit 0
fi

# Signal a verified PID; use the group only if it leads its own group.
sig_proc() {  # sig pid
  local pgid
  pgid="$(ps -o pgid= -p "$2" 2>/dev/null | tr -d ' ')"
  if [ -n "$pgid" ] && [ "$pgid" = "$2" ]; then
    kill -"$1" -- "-$2" 2>/dev/null
  else
    kill -"$1" "$2" 2>/dev/null
  fi
  return 0
}

# 1. Graceful: ask the supervisor to run its cleanup trap (stops backend + Vite).
if sup_alive; then
  kill -TERM "$SUP" 2>/dev/null
  echo "   • Sent TERM to supervisor (PID $SUP)."
fi

wait_dead() {  # up to ~4s
  for _ in $(seq 1 20); do
    sup_alive || back_alive || front_alive || return 0
    sleep 0.2
  done
  return 1
}

if ! wait_dead; then
  # 2. Forced, only for verified recorded PIDs still alive.
  front_alive && sig_proc TERM "$FRONT"
  back_alive  && sig_proc TERM "$BACK"
  sup_alive   && sig_proc TERM "$SUP"
  sleep 1
  if front_alive; then echo "   • PID $FRONT still alive, sending KILL."; sig_proc KILL "$FRONT"; fi
  if back_alive;  then echo "   • PID $BACK still alive, sending KILL.";  sig_proc KILL "$BACK";  fi
  if sup_alive;   then echo "   • PID $SUP still alive, sending KILL.";   sig_proc KILL "$SUP";   fi
fi

drop_record
echo ""
echo "✅ All F1SION processes terminated."
