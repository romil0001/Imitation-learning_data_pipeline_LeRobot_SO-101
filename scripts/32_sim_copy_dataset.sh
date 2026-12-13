#!/usr/bin/env bash
# Build a MuJoCo twin of a real dataset (open-loop action replay → new dataset).
#
#   bash scripts/32_sim_copy_dataset.sh
#   SOURCE=so101_bag_clip_bowl_trimmed DEST=so101_bag_clip_bowl_trimmed_sim bash scripts/32_sim_copy_dataset.sh
#   DEPTH=1 bash scripts/32_sim_copy_dataset.sh   # also write synthetic wrist depth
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

SOURCE="${SOURCE:-so101_bag_clip_bowl_trimmed}"
DEST="${DEST:-${SOURCE}_sim}"
SIM_TASK="${SIM_TASK:-bag_clip}"
DEPTH="${DEPTH:-0}"
# Default empty → copy source cams that exist in sim (wrist,overhead,base).
CAMERAS="${CAMERAS:-}"
# IK retarget onto the grasp-matched clip (set NO_IK=1 to disable).
NO_IK="${NO_IK:-0}"
MAX_EPISODES="${MAX_EPISODES:-}"
HUB_PATH="${HUB_PATH:-lerobot/so101-tabletop-mujoco@4684f500b94d07194f2c860314c4e27cb9349e8c}"
PY="$(conda_lerobot_python)"

echo "============================================================"
echo " SIM-COPY dataset"
echo " Source:  $SOURCE"
echo " Dest:    $DEST"
echo " Cameras: ${CAMERAS:-source∩sim}"
echo " Depth:   $DEPTH"
echo " IK:      $([ "$NO_IK" = "1" ] && echo off || echo on)"
echo "============================================================"

ARGS=(
  "$PY" -m so101 sim-copy
  --source="$SOURCE"
  --dest="$DEST"
  --sim-task="$SIM_TASK"
  --hub-path="$HUB_PATH"
)
if [[ -n "$MAX_EPISODES" ]]; then
  ARGS+=(--max-episodes="$MAX_EPISODES")
fi
if [[ -n "$CAMERAS" ]]; then
  ARGS+=(--cameras="$CAMERAS")
fi
if [[ "$NO_IK" == "1" || "$NO_IK" == "true" || "$NO_IK" == "yes" ]]; then
  ARGS+=(--no-ik)
fi
if [[ "$DEPTH" == "1" || "$DEPTH" == "true" || "$DEPTH" == "yes" ]]; then
  ARGS+=(--depth)
fi

run_logged sim_copy "${ARGS[@]}"

echo
echo "Done → data/datasets/$DEST"
