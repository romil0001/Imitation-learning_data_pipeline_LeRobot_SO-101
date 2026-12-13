#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=scripts/_common.sh
source "$ROOT/scripts/_common.sh"
require_conda_lerobot

export _SO101_IS_DASHBOARD=1

echo "Operator site: cameras + joints + session log + bash script launcher"
echo "Open http://127.0.0.1:8080  — keep this running while you teleop/record/eval."
echo "ZMQ: dashboard republishes Omen frames on 127.0.0.1 so eval survives flaky Wi-Fi."
if load_camera; then
  echo "Camera backend: $CAMERA_BACKEND"
  if [[ "$CAMERA_BACKEND" == "zmq" ]]; then
    echo "ZMQ: $ZMQ_HOST:${ZMQ_PORT:-5555} names=${CAMERA_NAMES:-$CAMERA_NAME} depth=${CAMERA_USE_DEPTH:-false}"
  fi
else
  echo "No camera.env yet — dashboard will show blank feeds until you set ZMQ_HOST."
fi

HOST="${DASHBOARD_HOST:-127.0.0.1}"
PORT="${DASHBOARD_PORT:-8080}"
# Reclaim the port if a previous dashboard (or other process) is still listening.
if command -v lsof >/dev/null 2>&1; then
  stale_pids="$(lsof -tiTCP:"$PORT" -sTCP:LISTEN 2>/dev/null || true)"
  if [[ -n "${stale_pids}" ]]; then
    echo "Port ${PORT} busy (pids: ${stale_pids}) — stopping old listener…"
    # shellcheck disable=SC2086
    kill ${stale_pids} 2>/dev/null || true
    for _ in 1 2 3 4 5 6 7 8 9 10; do
      if ! lsof -tiTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
        break
      fi
      sleep 0.2
    done
    still="$(lsof -tiTCP:"$PORT" -sTCP:LISTEN 2>/dev/null || true)"
    if [[ -n "${still}" ]]; then
      echo "Force-killing stubborn pids: ${still}"
      # shellcheck disable=SC2086
      kill -9 ${still} 2>/dev/null || true
      sleep 0.2
    fi
  fi
fi
echo "Dashboard: http://${HOST}:${PORT}/"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
"$(conda_lerobot_python)" "$ROOT/dashboard/app.py" --host "$HOST" --port "$PORT"
