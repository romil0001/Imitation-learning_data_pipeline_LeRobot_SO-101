#!/usr/bin/env bash
# Shared helpers for SO-101 hardware configuration scripts. Source me; do not execute.

project_root() {
  local here
  here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
  printf '%s' "$here"
}

banner_follower_only() {
  cat <<'EOF'
============================================================
 FOLLOWER ONLY
 - Power ON:  FOLLOWER bus + 12V PSU + USB
 - Power OFF: LEADER bus (unplug USB and/or 12V)
============================================================
EOF
}

banner_leader_only() {
  cat <<'EOF'
============================================================
 LEADER ONLY
 - Power ON:  LEADER bus + 12V PSU + USB
 - Power OFF: FOLLOWER bus (unplug USB and/or 12V)
============================================================
EOF
}

banner_both_arms() {
  cat <<'EOF'
============================================================
 BOTH ARMS (teleop)
 - Power ON: FOLLOWER bus + 12V + USB
 - Power ON: LEADER bus + 12V + USB
============================================================
EOF
}

load_ports() {
  local root ports
  root="$(project_root)"
  ports="${PORTS_FILE:-$root/config/ports.env}"
  if [[ ! -f "$ports" ]]; then
    echo "Missing $ports — run scripts/01_find_port.sh first (or copy ports.env.example)." >&2
    return 1
  fi
  # shellcheck disable=SC1090
  set -a
  source "$ports"
  set +a
  FOLLOWER_ID="${FOLLOWER_ID:-my_follower_arm}"
  LEADER_ID="${LEADER_ID:-my_leader_arm}"
  # Feetech STS3215 position PID (written on connect). Softer P + higher D reduces jitter.
  FOLLOWER_P="${FOLLOWER_P:-10}"
  FOLLOWER_I="${FOLLOWER_I:-0}"
  FOLLOWER_D="${FOLLOWER_D:-48}"
  FOLLOWER_BUS_RETRIES="${FOLLOWER_BUS_RETRIES:-8}"
  FOLLOWER_PID_ARGS=(
    --robot.position_p_coefficient="$FOLLOWER_P"
    --robot.position_i_coefficient="$FOLLOWER_I"
    --robot.position_d_coefficient="$FOLLOWER_D"
    --robot.num_read_retries="$FOLLOWER_BUS_RETRIES"
  )
  if [[ -z "${FOLLOWER_PORT:-}" || -z "${LEADER_PORT:-}" ]]; then
    echo "FOLLOWER_PORT and LEADER_PORT must be set in $ports" >&2
    return 1
  fi
  if [[ "$FOLLOWER_PORT" == CHANGE_ME* || "$LEADER_PORT" == CHANGE_ME* ]]; then
    echo "Replace CHANGE_ME_* placeholders in $ports" >&2
    return 1
  fi
  if [[ "$FOLLOWER_PORT" == "$LEADER_PORT" ]]; then
    echo "FOLLOWER_PORT and LEADER_PORT must be different devices (got $FOLLOWER_PORT)" >&2
    return 1
  fi
  return 0
}

require_follower_port_exists() {
  if [[ ! -e "$FOLLOWER_PORT" ]]; then
    echo "FOLLOWER_PORT '$FOLLOWER_PORT' does not exist — is the follower connected? Re-run scripts/01_find_port.sh if the device path changed." >&2
    return 1
  fi
  return 0
}

require_leader_port_exists() {
  if [[ ! -e "$LEADER_PORT" ]]; then
    echo "LEADER_PORT '$LEADER_PORT' does not exist — is the leader connected? Re-run scripts/01_find_port.sh if the device path changed." >&2
    return 1
  fi
  return 0
}

# A project .venv on PATH can sit ahead of conda. Drop it so `python` is the
# lerobot env (pyzmq, torch, Hugging Face lerobot).
drop_active_venv() {
  if [[ -z "${VIRTUAL_ENV:-}" ]]; then
    return 0
  fi
  local venv_bin="${VIRTUAL_ENV}/bin"
  if declare -F deactivate >/dev/null 2>&1; then
    deactivate >/dev/null 2>&1 || true
  fi
  local new_path="" part rest="$PATH"
  while [[ -n "$rest" ]]; do
    if [[ "$rest" == *:* ]]; then
      part="${rest%%:*}"
      rest="${rest#*:}"
    else
      part="$rest"
      rest=""
    fi
    if [[ "$part" != "$venv_bin" ]]; then
      if [[ -z "$new_path" ]]; then
        new_path="$part"
      else
        new_path="${new_path}:${part}"
      fi
    fi
  done
  PATH="$new_path"
  unset VIRTUAL_ENV
  hash -r 2>/dev/null || true
}

conda_lerobot_python() {
  if [[ -n "${CONDA_PREFIX:-}" && -x "${CONDA_PREFIX}/bin/python" ]]; then
    printf '%s' "${CONDA_PREFIX}/bin/python"
  else
    command -v python
  fi
}

require_conda_lerobot() {
  if ! command -v conda >/dev/null 2>&1; then
    echo "conda not found. Install Miniconda, then re-run env/setup_env.sh" >&2
    return 1
  fi
  drop_active_venv
  # shellcheck disable=SC1091
  eval "$(conda shell.bash hook)"
  if ! conda activate lerobot; then
    echo "Failed to activate conda env 'lerobot'. Run bash env/setup_env.sh" >&2
    return 1
  fi
  hash -r 2>/dev/null || true
  export PATH="${CONDA_PREFIX}/bin:${PATH}"
  local py
  py="$(conda_lerobot_python)"
  if ! "$py" -c "import lerobot" >/dev/null 2>&1; then
    echo "lerobot not installed in conda env 'lerobot' ($py). Run bash env/setup_env.sh" >&2
    return 1
  fi
  echo "Using Python: $py"
  return 0
}

detect_torch_device() {
  "$(conda_lerobot_python)" - <<'PY'
import torch
if torch.cuda.is_available():
    print("cuda")
elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
    print("mps")
else:
    print("cpu")
PY
}

dataset_local_root() {
  local root
  root="$(project_root)"
  printf '%s' "$root/data/datasets/${DATASET_NAME:-so101_bag_clip_bowl}"
}

dataset_episode_count() {
  local root info
  root="$(dataset_local_root)"
  info="$root/meta.json"
  if [[ ! -f "$info" ]]; then
    printf '0'
    return 0
  fi
  "$(conda_lerobot_python)" -c "import json,sys; print(json.load(open(sys.argv[1])).get('episode_count', 0))" "$info"
}

require_local_dataset() {
  local root
  root="$(dataset_local_root)"
  if [[ ! -f "$root/meta.json" ]]; then
    echo "No local dataset at $root" >&2
    echo "Record demos first: bash scripts/08_record.sh  (aim for ~50 episodes for ACT)." >&2
    return 1
  fi
  return 0
}

require_saved_episode() {
  local n want
  want="${1:-0}"
  n="$(dataset_episode_count)"
  if [[ "$n" -lt 1 ]]; then
    echo "Dataset exists but has 0 saved episodes." >&2
    echo "Finish the take in the record terminal: n = save, then n again after Reset. Replay only after that." >&2
    return 1
  fi
  if [[ "$want" -ge "$n" ]]; then
    echo "Episode $want does not exist yet (saved episodes: 0-$((n - 1)))." >&2
    return 1
  fi
  return 0
}

confirm_continue() {
  # Dashboard / CI / -y paths: skip the Enter prompt.
  if [[ "${INTERACTIVE:-1}" == "0" || "${DASHBOARD_LAUNCH:-0}" == "1" || "${YES:-0}" == "1" ]]; then
    echo "Skipping hardware confirm (non-interactive / dashboard launch)."
    return 0
  fi
  read -r -p "Confirm hardware matches the banner above, then press Enter (Ctrl-C to abort) "
}

# Start scripts/09_dashboard.sh in the background if http://HOST:PORT is down.
# Eval scripts should call this before load_camera so the localhost ZMQ relay can attach.
ensure_dashboard() {
  local root host port log pid_file
  if [[ "${SKIP_DASHBOARD:-0}" == "1" ]]; then
    return 0
  fi
  root="$(project_root)"
  host="${DASHBOARD_HOST:-127.0.0.1}"
  port="${DASHBOARD_PORT:-8080}"
  if curl -sf -m 1 "http://${host}:${port}/" >/dev/null 2>&1; then
    echo "Dashboard already up: http://${host}:${port}/"
    return 0
  fi
  mkdir -p "$root/outputs"
  log="$root/outputs/dashboard_launch.log"
  pid_file="$root/outputs/dashboard.pid"
  echo "Starting dashboard → http://${host}:${port}/ (log: $log)"
  (
    cd "$root"
    # Avoid nested interactive prompts when spawned from eval.
    INTERACTIVE=0 DASHBOARD_LAUNCH=1 bash scripts/09_dashboard.sh
  ) >>"$log" 2>&1 &
  echo $! >"$pid_file"
  local i
  for i in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20; do
    if curl -sf -m 1 "http://${host}:${port}/" >/dev/null 2>&1; then
      echo "Dashboard ready: http://${host}:${port}/"
      return 0
    fi
    sleep 0.25
  done
  echo "WARN: dashboard did not answer on http://${host}:${port}/ — check $log" >&2
  return 0
}

# Prefer dashboard localhost relay, then ZMQ_HOSTS (Ethernet then Wi-Fi); else ZMQ_HOST.
resolve_zmq_host() {
  local port="${ZMQ_PORT:-5555}"
  local -a candidates=()
  local raw h
  if [[ -n "${ZMQ_HOSTS:-}" ]]; then
    local IFS=','
    # shellcheck disable=SC2206
    local -a parts=(${ZMQ_HOSTS})
    unset IFS
    for raw in "${parts[@]}"; do
      h="${raw#"${raw%%[![:space:]]*}"}"
      h="${h%"${h##*[![:space:]]}"}"
      if [[ -n "$h" && "$h" != CHANGE_ME* ]]; then
        candidates+=("$h")
      fi
    done
  elif [[ -n "${ZMQ_HOST:-}" && "$ZMQ_HOST" != CHANGE_ME* ]]; then
    candidates+=("$ZMQ_HOST")
  fi
  if [[ ${#candidates[@]} -eq 0 ]]; then
    return 1
  fi
  # Dashboard republishes Omen frames on 127.0.0.1 — survives flaky Wi-Fi new connects.
  if nc -z -G 1 127.0.0.1 "$port" >/dev/null 2>&1; then
    ZMQ_HOST="127.0.0.1"
    echo "ZMQ: using $ZMQ_HOST:$port (dashboard relay)" >&2
    return 0
  fi
  for h in "${candidates[@]}"; do
    if [[ "$h" == "127.0.0.1" || "$h" == "localhost" ]]; then
      continue
    fi
    if nc -z -G 1 "$h" "$port" >/dev/null 2>&1; then
      ZMQ_HOST="$h"
      echo "ZMQ: using $ZMQ_HOST:$port (reachable)" >&2
      return 0
    fi
  done
  for h in "${candidates[@]}"; do
    if [[ "$h" != "127.0.0.1" && "$h" != "localhost" ]]; then
      ZMQ_HOST="$h"
      echo "ZMQ: no candidate reachable; using $ZMQ_HOST:$port" >&2
      return 0
    fi
  done
  ZMQ_HOST="${candidates[0]}"
  echo "ZMQ: no candidate reachable; using $ZMQ_HOST:$port" >&2
  return 0
}

load_camera() {
  local root cam
  root="$(project_root)"
  cam="${CAMERA_FILE:-$root/config/camera.env}"
  if [[ ! -f "$cam" ]]; then
    echo "Missing $cam — plug in the D405 and run scripts/07_find_cameras.sh" >&2
    return 1
  fi
  # shellcheck disable=SC1090
  set -a
  source "$cam"
  set +a
  CAMERA_NAME="${CAMERA_NAME:-front}"
  CAMERA_NAMES="${CAMERA_NAMES:-$CAMERA_NAME}"
  CAMERA_WIDTH="${CAMERA_WIDTH:-640}"
  CAMERA_HEIGHT="${CAMERA_HEIGHT:-480}"
  CAMERA_FPS="${CAMERA_FPS:-30}"
  CAMERA_USE_DEPTH="${CAMERA_USE_DEPTH:-false}"
  CAMERA_BACKEND="${CAMERA_BACKEND:-opencv}"
  CAMERA_INDEX="${CAMERA_INDEX:-0}"
  ZMQ_HOST="${ZMQ_HOST:-}"
  ZMQ_HOSTS="${ZMQ_HOSTS:-}"
  ZMQ_PORT="${ZMQ_PORT:-5555}"
  if [[ "$CAMERA_BACKEND" == "intelrealsense" ]]; then
    if [[ -z "${CAMERA_SERIAL:-}" || "$CAMERA_SERIAL" == CHANGE_ME* ]]; then
      echo "Set CAMERA_SERIAL in $cam (run scripts/07_find_cameras.sh)" >&2
      return 1
    fi
  elif [[ "$CAMERA_BACKEND" == "zmq" ]]; then
    if ! resolve_zmq_host; then
      echo "Set ZMQ_HOST or ZMQ_HOSTS in $cam (e.g. 192.168.2.2,192.168.0.59)." >&2
      return 1
    fi
  elif [[ -z "${CAMERA_INDEX:-}" ]]; then
    echo "Set CAMERA_INDEX in $cam for opencv backend" >&2
    return 1
  fi
  return 0
}

# JSON fragment for --robot.cameras=...
robot_cameras_json() {
  local backend="${CAMERA_BACKEND:-opencv}"
  local names_csv="${CAMERA_NAMES:-${CAMERA_NAME:-front}}"
  local IFS=','
  local -a names=()
  local raw
  for raw in $names_csv; do
    raw="${raw#"${raw%%[![:space:]]*}"}"
    raw="${raw%"${raw##*[![:space:]]}"}"
    [[ -n "$raw" ]] && names+=("$raw")
  done
  unset IFS
  if [[ ${#names[@]} -eq 0 ]]; then
    names=("front")
  fi
  local parts=()
  local n
  if [[ "$backend" == "intelrealsense" ]]; then
    local depth="${CAMERA_USE_DEPTH:-true}"
    for n in "${names[@]}"; do
      parts+=("$(printf '%s: {type: intelrealsense, serial_number_or_name: "%s", width: %s, height: %s, fps: %s, use_depth: %s, use_rgb: true}' \
        "$n" "${CAMERA_SERIAL}" "${CAMERA_WIDTH:-640}" "${CAMERA_HEIGHT:-480}" "${CAMERA_FPS:-30}" "$depth")")
    done
  elif [[ "$backend" == "zmq" ]]; then
    for n in "${names[@]}"; do
      parts+=("$(printf '%s: {type: zmq, server_address: "%s", port: %s, camera_name: "%s", width: %s, height: %s, fps: %s}' \
        "$n" "${ZMQ_HOST}" "${ZMQ_PORT:-5555}" "$n" "${CAMERA_WIDTH:-640}" "${CAMERA_HEIGHT:-480}" "${CAMERA_FPS:-15}")")
    done
  else
    for n in "${names[@]}"; do
      parts+=("$(printf '%s: {type: opencv, index_or_path: %s, width: %s, height: %s, fps: %s}' \
        "$n" "${CAMERA_INDEX:-0}" "${CAMERA_WIDTH:-1280}" "${CAMERA_HEIGHT:-720}" "${CAMERA_FPS:-15}")")
    done
  fi
  local joined
  joined=$(IFS=', '; echo "${parts[*]}")
  printf '{ %s }' "$joined"
}

session_log() {
  local root
  root="$(project_root)"
  mkdir -p "$root/outputs"
  printf '%s' "$root/outputs/session.log"
}

# Usage: run_logged label command [args...]
run_logged() {
  local label="$1"
  shift
  local log
  log="$(session_log)"
  {
    echo
    echo "===== $(date '+%Y-%m-%d %H:%M:%S') $label ====="
    PYTHONUNBUFFERED=1 "$@"
  } 2>&1 | tee -a "$log"
}

so101_python() {
  local root
  root="$(project_root)"
  export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
  "$(conda_lerobot_python)" -m so101 "$@"
}
