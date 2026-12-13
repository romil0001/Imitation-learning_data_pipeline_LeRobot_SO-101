#!/usr/bin/env bash
# Open-loop replay of a dataset in MuJoCo (verify motions before real arm).
#
#   DATASET_NAME=sim_bag_clip_replay bash scripts/31_sim_replay.sh
#   DATASET_NAME=so101_bag_clip_bowl_trimmed EPISODE=0 bash scripts/31_sim_replay.sh
#   VIEWER=1 bash scripts/31_sim_replay.sh
# Then on hardware:
#   DATASET_NAME=sim_bag_clip_replay EPISODE=0 bash scripts/12_replay.sh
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

DATASET_NAME="${DATASET_NAME:-sim_bag_clip_replay}"
SIM_TASK="${SIM_TASK:-bag_clip}"
VIEWER="${VIEWER:-0}"
FAST="${FAST:-1}"
ALL="${ALL:-1}"
EPISODE="${EPISODE:-0}"
MAX_EPISODES="${MAX_EPISODES:-}"
HUB_PATH="${HUB_PATH:-lerobot/so101-tabletop-mujoco@4684f500b94d07194f2c860314c4e27cb9349e8c}"

PY="$(conda_lerobot_python)"
if [[ "$VIEWER" == "1" || "$VIEWER" == "true" || "$VIEWER" == "yes" ]]; then
  case "$(uname -s)" in
    Darwin*)
      unset MUJOCO_GL || true
      if [[ -x "${CONDA_PREFIX}/bin/mjpython" ]]; then
        PY="${CONDA_PREFIX}/bin/mjpython"
      elif command -v mjpython >/dev/null 2>&1; then
        PY="$(command -v mjpython)"
      else
        echo "VIEWER=1 on macOS needs mjpython" >&2
        exit 1
      fi
      ;;
    Linux*) export MUJOCO_GL=glfw ;;
  esac
fi

echo "============================================================"
echo " SIM REPLAY — open-loop actions in MuJoCo"
echo " Dataset: $DATASET_NAME"
echo " All:     $ALL  episode=$EPISODE  max=${MAX_EPISODES:-none}"
echo " Fast:    $FAST  viewer=$VIEWER"
echo "============================================================"

ARGS=(
  "$PY" -m so101 replay
  --sim
  --sim-task="$SIM_TASK"
  --dataset="$DATASET_NAME"
  --hub-path="$HUB_PATH"
  --yes
)
if [[ "$ALL" == "1" || "$ALL" == "true" || "$ALL" == "yes" ]]; then
  ARGS+=(--all)
  if [[ -n "$MAX_EPISODES" ]]; then
    ARGS+=(--max-episodes="$MAX_EPISODES")
  fi
else
  ARGS+=(--episode="$EPISODE")
fi
if [[ "$FAST" == "1" || "$FAST" == "true" || "$FAST" == "yes" ]]; then
  ARGS+=(--fast)
fi
if [[ "$VIEWER" == "1" || "$VIEWER" == "true" || "$VIEWER" == "yes" ]]; then
  ARGS+=(--sim-viewer)
fi

run_logged sim_replay "${ARGS[@]}"

echo
echo "Wrist videos → outputs/sim_replay/$DATASET_NAME/"
echo "If motions look right, run on real:"
echo "  DATASET_NAME=$DATASET_NAME EPISODE=0 bash scripts/12_replay.sh"
