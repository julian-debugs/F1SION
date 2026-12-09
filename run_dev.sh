#!/usr/bin/env bash
# F1SION Development Runner
# Starts FastAPI backend (8000) and Vite frontend (5173) as recorded PIDs.
# Only the processes started here are ever stopped; nothing is killed by name.
# Set F1SION_NO_BROWSER=1 to skip opening the browser.

set -e
cd "$(dirname "$0")"
ROOT="$(pwd)"
RUN_DIR="$ROOT/.run"
PIDFILE="$RUN_DIR/f1sion.pid"
BACKEND_PORT=8000
FRONTEND_PORT=5173

port_owner() { lsof -nP -iTCP:"$1" -sTCP:LISTEN -t 2>/dev/null | head -n1; }

proc_start() { ps -o lstart= -p "$1" 2>/dev/null | sed 's/^ *//;s/ *$//'; }
# A PID is "ours" only if it is alive AND its start time matches the recorded one
# (guards against PID reuse after a crash or reboot).
is_ours() { [ -n "$1" ] && [ -n "$2" ] && [ "$(proc_start "$1")" = "$2" ]; }
pf_get() { sed -n "s/^$1=//p" "$PIDFILE" | head -n1; }

mkdir -p "$RUN_DIR"
LOCK="$RUN_DIR/start.lock"
HAVE_LOCK=0
release_lock() { [ "$HAVE_LOCK" = "1" ] && { rm -f "$LOCK/owner"; rmdir "$LOCK" 2>/dev/null; }; HAVE_LOCK=0; return 0; }
if ! mkdir "$LOCK" 2>/dev/null; then
  LOCK_PID="$(cat "$LOCK/owner" 2>/dev/null || true)"
  if [ -n "$LOCK_PID" ] && kill -0 "$LOCK_PID" 2>/dev/null; then
    echo "❌ Another ./run_dev.sh is starting (PID $LOCK_PID). Try again in a moment."
    exit 1
  fi
  rm -f "$LOCK/owner"; rmdir "$LOCK" 2>/dev/null   # stale lock from a dead starter
  mkdir "$LOCK" 2>/dev/null || { echo "❌ Could not acquire start lock."; exit 1; }
fi
HAVE_LOCK=1
echo "$$" > "$LOCK/owner"
trap release_lock EXIT

# 1. Refuse to start if a session is already running or ports are taken by others.
if [ -f "$PIDFILE" ]; then
  OLD_SUP="$(pf_get supervisor)"
  if is_ours "$OLD_SUP" "$(pf_get supervisor_start)"; then
    echo "❌ F1SION is already running (supervisor PID $OLD_SUP). Run './stop.sh' first."
    exit 1
  fi
  echo "ℹ️  Stale pidfile (recorded processes are gone or PIDs were reused); removing it. Nothing was signalled."
  rm -f "$PIDFILE"
fi

echo "Checking ports..."
for p in $BACKEND_PORT $FRONTEND_PORT; do
  owner="$(port_owner "$p")"
  if [ -n "$owner" ]; then
    echo "❌ Port $p is already in use by PID $owner ($(ps -o command= -p "$owner" 2>/dev/null | cut -c1-80))."
    echo "   Not killing unknown processes. Stop that process yourself, then re-run."
    exit 1
  fi
done

BACKEND_PID=""
FRONTEND_PID=""
CLEANED=0

# Stop a child we spawned: TERM, short wait, KILL only if still alive.
# Signal the whole group only when the child leads its own group (pgid == pid).
stop_group() {
  local pid="$1" pgid sig
  [ -n "$pid" ] || return 0
  for sig in TERM KILL; do
    pgid="$(ps -o pgid= -p "$pid" 2>/dev/null | tr -d ' ')"
    [ -n "$pgid" ] || return 0   # already gone
    if [ "$pgid" = "$pid" ]; then
      kill -"$sig" -- "-$pid" 2>/dev/null || true
    else
      kill -"$sig" "$pid" 2>/dev/null || true
    fi
    for _ in 1 2 3 4 5 6 7 8 9 10; do
      kill -0 "$pid" 2>/dev/null || return 0
      sleep 0.3
    done
  done
}

write_pidfile() {  # atomic: supervisor, backend, frontend with start times
  {
    echo "supervisor=$$"
    echo "supervisor_start=$(proc_start $$)"
    echo "backend=$BACKEND_PID"
    echo "backend_start=${BACKEND_PID:+$(proc_start "$BACKEND_PID")}"
    echo "frontend=$FRONTEND_PID"
    echo "frontend_start=${FRONTEND_PID:+$(proc_start "$FRONTEND_PID")}"
  } > "$PIDFILE.tmp" && mv "$PIDFILE.tmp" "$PIDFILE"
}

cleanup() {
  [ "$CLEANED" = "1" ] && return
  CLEANED=1
  trap - SIGINT SIGTERM EXIT
  echo ""
  echo "🏁 Stopping F1SION development servers..."
  stop_group "$FRONTEND_PID"
  stop_group "$BACKEND_PID"
  rm -f "$PIDFILE"
  release_lock
  echo "✅ All servers stopped cleanly."
  exit 0
}

trap cleanup SIGINT SIGTERM EXIT

# Record the session BEFORE spawning so a crash mid-start leaves a record.
write_pidfile

echo "=========================================================="
echo "🏎️  F1SION — Beyond the race. Into the data.               "
echo "=========================================================="

# Job control gives each child its own process group (pgid == pid), so the
# whole tree (npx wrapper + node/vite, uvicorn) can be stopped as a unit.
set -m

# 2. Start FastAPI Backend (shutdown endpoint enabled only for this session)
echo "Starting FastAPI backend on http://127.0.0.1:$BACKEND_PORT ..."
(
  cd "$ROOT/backend"
  export F1SION_ALLOW_SHUTDOWN=1
  export F1SION_SUPERVISOR_PID=$$   # $$ is the supervisor even inside a subshell
  exec env PYTHONPATH=. .venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port $BACKEND_PORT < /dev/null
) &
BACKEND_PID=$!
write_pidfile

# 3. Wait for backend to be ready
sleep 2

# 4. Start Frontend with strict port
echo "Starting Vite frontend on http://localhost:$FRONTEND_PORT ..."
(
  cd "$ROOT/frontend"
  export PATH="/opt/homebrew/bin:$PATH"
  exec npx vite --host 127.0.0.1 --port $FRONTEND_PORT --strictPort < /dev/null
) &
FRONTEND_PID=$!
write_pidfile
release_lock

# 5. Wait for frontend to be ready
sleep 2

echo ""
echo "✅ Both servers are online!"
echo "   • Frontend Dashboard:  http://localhost:$FRONTEND_PORT"
echo "   • Backend API Docs:    http://127.0.0.1:$BACKEND_PORT/docs"
echo ""

if [ "${F1SION_NO_BROWSER:-0}" != "1" ]; then
  echo "🌐 Opening browser automatically..."
  if command -v open &> /dev/null; then
      open "http://localhost:$FRONTEND_PORT"
  elif command -v xdg-open &> /dev/null; then
      xdg-open "http://localhost:$FRONTEND_PORT"
  else
      echo "   Could not auto-open browser. Please visit http://localhost:$FRONTEND_PORT manually."
  fi
fi

echo ""
echo "👉 HOW TO STOP PROPERLY:"
echo "   1. Press Ctrl + C in this terminal window"
echo "   2. OR click the red 'STOP' button in the dashboard header"
echo "   3. OR run './stop.sh' from any other terminal"
echo "=========================================================="
echo ""

# Wait on the recorded children only; a trapped signal interrupts this.
wait "$BACKEND_PID" "$FRONTEND_PID" || true
