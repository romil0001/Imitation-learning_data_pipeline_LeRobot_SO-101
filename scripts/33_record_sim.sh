#!/usr/bin/env bash
# Leader → MuJoCo sim teleop recording (PincOpen EE + D405-style wrist cam).
#
#   bash scripts/33_record_sim.sh
#   MOCK_LEADER=1 bash scripts/33_record_sim.sh   # no USB leader (smoke)
#   VIEWER=1 bash scripts/33_record_sim.sh        # mjpython + GLFW on macOS
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=scripts/_common.sh
source "$ROOT/scripts/_common.sh"
require_conda_lerobot

if [[ -z "${MUJOCO_GL:-}" ]]; then
  case "$(uname -s)" in
    Linux*) export MUJOCO_GL=egl ;;
    Darwin*) unset MUJOCO_GL || true ;;
    *) unset MUJOCO_GL || true ;;
  esac
fi
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

DATASET_NAME="${DATASET_NAME:-so101_bag_clip_sim_teleop}"
NUM_EPISODES="${NUM_EPISODES:-50}"
TASK="${TASK:-Place bag clip in bowl}"
CONDITION="${CONDITION:-}"
CAMERAS="${CAMERAS:-wrist,overhead,base}"
MOCK_LEADER="${MOCK_LEADER:-0}"
VIEWER="${VIEWER:-0}"
NO_DEPTH="${NO_DEPTH:-0}"
HUB_PATH="${HUB_PATH:-}"

PY="$(conda_lerobot_python)"
if [[ "$VIEWER" == "1" || "$VIEWER" == "true" || "$VIEWER" == "yes" ]]; then
  if [[ "$(uname -s)" == "Darwin" ]]; then
    MJ="$(dirname "$PY")/mjpython"
    if [[ -x "$MJ" ]]; then
      PY="$MJ"
    fi
  fi
fi

echo "============================================================"
echo " SIM TELEOP record (Pinc MuJoCo + D405 wrist)"
echo " Dataset: $DATASET_NAME"
echo " Cams:    $CAMERAS"
echo " Mock:    $MOCK_LEADER  Viewer: $VIEWER  Depth: $([ "$NO_DEPTH" = 1 ] && echo off || echo on)"
echo "============================================================"

if [[ "$MOCK_LEADER" != "1" && "$MOCK_LEADER" != "true" && "$MOCK_LEADER" != "yes" ]]; then
  load_ports
  require_leader_port_exists
  echo "Leader: $LEADER_PORT ($LEADER_ID)  — follower arm NOT required"
fi

ARGS=(
  "$PY" -m so101 record
  --sim
  --dataset="$DATASET_NAME"
  --num-episodes="$NUM_EPISODES"
  --task="$TASK"
  --cameras="$CAMERAS"
  --yes
)
if [[ -n "$CONDITION" ]]; then
  ARGS+=(--condition="$CONDITION")
fi
if [[ "$VIEWER" == "1" || "$VIEWER" == "true" || "$VIEWER" == "yes" ]]; then
  ARGS+=(--sim-viewer)
fi
if [[ "$MOCK_LEADER" == "1" || "$MOCK_LEADER" == "true" || "$MOCK_LEADER" == "yes" ]]; then
  ARGS+=(--mock-leader)
fi
if [[ "$NO_DEPTH" == "1" || "$NO_DEPTH" == "true" || "$NO_DEPTH" == "yes" ]]; then
  ARGS+=(--no-depth)
fi
if [[ -n "$HUB_PATH" ]]; then
  ARGS+=(--hub-path="$HUB_PATH")
fi

run_logged record_sim "${ARGS[@]}"

echo
echo "Done → data/datasets/$DATASET_NAME"
