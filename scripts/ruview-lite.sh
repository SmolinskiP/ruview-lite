#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_DIR="$ROOT/.run"
LOG_DIR="$RUN_DIR/logs"
PID_FILE="$RUN_DIR/ruview-lite.pid"
LOG_FILE="$LOG_DIR/server.log"

# Windows venvs put the interpreter under Scripts/, POSIX under bin/
if [[ -x "$ROOT/.venv/bin/python" ]]; then
  DEFAULT_PYTHON="$ROOT/.venv/bin/python"
else
  DEFAULT_PYTHON="$ROOT/.venv/Scripts/python.exe"
fi
PYTHON="${RUVIEW_LITE_PYTHON:-$DEFAULT_PYTHON}"
HTTP_BIND="${RUVIEW_LITE_HTTP:-0.0.0.0:8099}"
UDP_PORT="${RUVIEW_LITE_UDP_PORT:-5005}"
REPLAY_FILE="${RUVIEW_LITE_REPLAY:-}"
REPLAY_SPEED="${RUVIEW_LITE_REPLAY_SPEED:-8}"

mkdir -p "$RUN_DIR" "$LOG_DIR"

pid_alive() {
  [[ -f "$PID_FILE" ]] || return 1
  local pid
  pid="$(cat "$PID_FILE" 2>/dev/null || true)"
  [[ -n "$pid" ]] || return 1
  kill -0 "$pid" 2>/dev/null
}

lan_ip() {
  if command -v ip >/dev/null 2>&1; then
    ip route get 1.1.1.1 2>/dev/null | awk '{for (i=1;i<=NF;i++) if ($i=="src") {print $(i+1); exit}}'
  else  # Windows: ask the OS which local address routes to the internet
    powershell -NoProfile -Command \
      "(Find-NetRoute -RemoteIPAddress 1.1.1.1)[0].IPAddress" 2>/dev/null | tr -d '\r'
  fi
}

server_url() {
  local port host
  port="${HTTP_BIND##*:}"
  host="$(lan_ip)"
  [[ -n "$host" ]] || host="127.0.0.1"
  echo "http://$host:$port/"
}

start_server() {
  if pid_alive; then
    echo "ruview-lite already running: pid $(cat "$PID_FILE")"
    echo "url: $(server_url)"
    return 0
  fi

  if [[ ! -x "$PYTHON" ]]; then
    echo "missing python venv: $PYTHON" >&2
    exit 1
  fi

  local args=(src/server.py --http "$HTTP_BIND" --udp-port "$UDP_PORT")
  if [[ -n "$REPLAY_FILE" ]]; then
    args=(src/server.py --replay "$REPLAY_FILE" --speed "$REPLAY_SPEED" --http "$HTTP_BIND")
  fi

  (
    cd "$ROOT"
    if command -v setsid >/dev/null 2>&1; then
      setsid env PYTHONUNBUFFERED=1 "$PYTHON" "${args[@]}" >"$LOG_FILE" 2>&1 < /dev/null &
    else  # Git Bash on Windows has no setsid
      env PYTHONUNBUFFERED=1 "$PYTHON" "${args[@]}" >"$LOG_FILE" 2>&1 < /dev/null &
    fi
    echo $! >"$PID_FILE"
  )

  local port
  port="${HTTP_BIND##*:}"
  for _ in {1..50}; do
    if ! pid_alive; then
      break
    fi
    if curl -fsS "http://127.0.0.1:$port/api/state" >/dev/null 2>&1; then
      echo "started ruview-lite: pid $(cat "$PID_FILE")"
      echo "url: $(server_url)"
      echo "udp: 0.0.0.0:$UDP_PORT"
      echo "log: $LOG_FILE"
      return 0
    fi
    sleep 0.1
  done

  if ! pid_alive; then
    echo "ruview-lite failed to start; last log lines:" >&2
    tail -n 80 "$LOG_FILE" >&2 || true
    exit 1
  fi
  echo "ruview-lite process is running but HTTP did not become ready; last log lines:" >&2
  tail -n 80 "$LOG_FILE" >&2 || true
  exit 1
}

stop_server() {
  if ! pid_alive; then
    rm -f "$PID_FILE"
    echo "ruview-lite is not running"
    return 0
  fi
  local pid
  pid="$(cat "$PID_FILE")"
  kill "$pid" 2>/dev/null || true
  for _ in {1..30}; do
    if ! kill -0 "$pid" 2>/dev/null; then
      rm -f "$PID_FILE"
      echo "stopped ruview-lite"
      return 0
    fi
    sleep 0.1
  done
  kill -9 "$pid" 2>/dev/null || true
  rm -f "$PID_FILE"
  echo "stopped ruview-lite (forced)"
}

status_server() {
  if pid_alive; then
    echo "running: pid $(cat "$PID_FILE")"
    echo "url: $(server_url)"
    echo "udp: 0.0.0.0:$UDP_PORT"
    curl -fsS "http://127.0.0.1:${HTTP_BIND##*:}/api/state" 2>/dev/null || true
    echo
  else
    echo "stopped"
  fi
}

train_model() {
  shopt -s nullglob
  local captures=("$ROOT"/data/captures/*.jsonl)
  if (( ${#captures[@]} == 0 )); then
    echo "no captures found in $ROOT/data/captures" >&2
    exit 1
  fi
  (
    cd "$ROOT"
    "$PYTHON" analysis/03_train_fingerprint.py "${captures[@]}" \
      --model-out state/fingerprint-model.json
  )
  echo "model ready: $ROOT/state/fingerprint-model.json"
  if pid_alive; then
    echo "server is running; model will hot-load on the next state tick"
  fi
}

case "${1:-status}" in
  start) start_server ;;
  stop) stop_server ;;
  restart) stop_server; start_server ;;
  status) status_server ;;
  train) train_model ;;
  logs) tail -n "${2:-120}" "$LOG_FILE" ;;
  tail) tail -f "$LOG_FILE" ;;
  url|urls) echo "$(server_url)" ;;
  *)
    echo "usage: $0 {start|stop|restart|status|train|logs [n]|tail|url}" >&2
    exit 2
    ;;
esac
