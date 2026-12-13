#!/usr/bin/env bash
# Residual SAC in MuJoCo SO-101 bag-clip → bowl (no USB / Omen).
#
#   YES=1 INTERACTIVE=0 bash scripts/30_residual_rl_sim.sh
#
# Optional:
#   VIEWER=1 bash scripts/30_residual_rl_sim.sh          # MuJoCo GLFW window
#   SAVE_REPLAY=1 bash scripts/30_residual_rl_sim.sh     # export episodes for real arm
#   # then: DATASET_NAME=sim_bag_clip_replay EPISODE=0 bash scripts/12_replay.sh
#   BASE=act  # uses outputs/train/act_so101_bag_clip_bowl_trimmed when present
#   SIM_TASK=tabletop  # Hub cubes→box instead of bag-clip
#
# Reset: config/home_qpos.yaml · clamps: ~/.cache/huggingface/lerobot/calibration/.../my_follower_arm.json
# Arm:   lerobot/so101-tabletop-mujoco@4684f500… (Hub menagerie)
# Deps:  pip install mujoco  (in the lerobot conda env)
# GL:    Linux headless defaults to MUJOCO_GL=egl; macOS leaves unset
# Viewer: macOS must run under mjpython — this script picks it when VIEWER=1.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=scripts/_common.sh
source "$ROOT/scripts/_common.sh"
require_conda_lerobot

# Linux headless: egl. macOS: leave unset or use glfw/cgl (egl is invalid).
if [[ -z "${MUJOCO_GL:-}" ]]; then
  case "$(uname -s)" in
    Linux*) export MUJOCO_GL=egl ;;
    Darwin*) unset MUJOCO_GL || true ;;
    *) unset MUJOCO_GL || true ;;
  esac
fi
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"

SIM_TASK="${SIM_TASK:-bag_clip}"
DATASET_NAME="${DATASET_NAME:-so101_bag_clip_bowl}"
TRIMMED_CKPT="$ROOT/outputs/train/act_${DATASET_NAME}_trimmed"
# Prefer scripted for quick smoke; set BASE=act to use trimmed ACT when present.
if [[ -z "${BASE:-}" ]]; then
  if [[ -d "$TRIMMED_CKPT" ]]; then
    BASE=act
  else
    BASE=scripted
  fi
fi
CONFIG="${CONFIG:-$ROOT/config/residual_rl_sim.yaml}"
if [[ "$SIM_TASK" == "tabletop" ]]; then
  GRASP_CONFIG="${GRASP_CONFIG:-$ROOT/config/sim_tabletop_grasp.yaml}"
else
  # Same YAML as real hybrid / residual-rl.
  GRASP_CONFIG="${GRASP_CONFIG:-$ROOT/config/hybrid_grasp.yaml}"
fi
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT/outputs/train/residual_rl_sim}"
NUM_EPISODES="${NUM_EPISODES:-5}"
DURATION="${DURATION:-20}"
HUB_PATH="${HUB_PATH:-lerobot/so101-tabletop-mujoco@4684f500b94d07194f2c860314c4e27cb9349e8c}"
CHECKPOINT="${CHECKPOINT:-${POLICY_PATH:-}}"
RESIDUAL_CKPT="${RESIDUAL_CKPT:-}"
VIEWER="${VIEWER:-0}"
SAVE_REPLAY="${SAVE_REPLAY:-0}"
REPLAY_DATASET="${REPLAY_DATASET:-sim_bag_clip_replay}"
DETERMINISTIC="${DETERMINISTIC:-0}"

if [[ "$BASE" == "act" && -z "$CHECKPOINT" && -d "$TRIMMED_CKPT" ]]; then
  CHECKPOINT="$TRIMMED_CKPT"
fi

PY="$(conda_lerobot_python)"
if [[ "$VIEWER" == "1" || "$VIEWER" == "true" || "$VIEWER" == "yes" ]]; then
  case "$(uname -s)" in
    Darwin*)
      # Do not force MUJOCO_GL=glfw — Renderer + mjpython + glfw aborts
      # ("NSWindow should only be instantiated on the main thread").
      unset MUJOCO_GL || true
      if [[ -x "${CONDA_PREFIX}/bin/mjpython" ]]; then
        PY="${CONDA_PREFIX}/bin/mjpython"
      elif command -v mjpython >/dev/null 2>&1; then
        PY="$(command -v mjpython)"
      else
        echo "VIEWER=1 on macOS needs mjpython (install mujoco in conda env lerobot)" >&2
        exit 1
      fi
      ;;
    Linux*)
      export MUJOCO_GL=glfw
      ;;
  esac
fi

echo "============================================================"
echo " residual-rl SIM — MuJoCo SO-101 ($SIM_TASK)"
echo " Python:  $PY"
echo " MUJOCO_GL=${MUJOCO_GL:-'(default)'}"
echo " Task:    $SIM_TASK"
echo " Base:    $BASE"
echo " Hub:     $HUB_PATH"
echo " Viewer:  $VIEWER"
echo " Save→real replay: $SAVE_REPLAY  dataset=$REPLAY_DATASET"
echo " Config:  $CONFIG"
echo " Grasp:   $GRASP_CONFIG"
echo " Output:  $OUTPUT_DIR"
echo " Episodes:$NUM_EPISODES × ${DURATION}s"
echo "============================================================"

ARGS=(
  "$PY" -m so101 residual-rl
  --sim
  --sim-task="$SIM_TASK"
  --base="$BASE"
  --dataset="$DATASET_NAME"
  --hub-path="$HUB_PATH"
  --config="$CONFIG"
  --grasp-config="$GRASP_CONFIG"
  --output-dir="$OUTPUT_DIR"
  --num-episodes="$NUM_EPISODES"
  --duration="$DURATION"
  --yes
)
if [[ "$VIEWER" == "1" || "$VIEWER" == "true" || "$VIEWER" == "yes" ]]; then
  ARGS+=(--sim-viewer)
fi
if [[ "$SAVE_REPLAY" == "1" || "$SAVE_REPLAY" == "true" || "$SAVE_REPLAY" == "yes" ]]; then
  ARGS+=(--save-replay --replay-dataset="$REPLAY_DATASET")
fi
if [[ "$DETERMINISTIC" == "1" || "$DETERMINISTIC" == "true" || "$DETERMINISTIC" == "yes" ]]; then
  ARGS+=(--deterministic)
fi
if [[ -n "$CHECKPOINT" ]]; then
  ARGS+=(--checkpoint="$CHECKPOINT")
fi
if [[ -n "$RESIDUAL_CKPT" ]]; then
  ARGS+=(--residual-checkpoint="$RESIDUAL_CKPT")
fi
if [[ "$BASE" == "act" && -z "$CHECKPOINT" ]]; then
  echo "BASE=act requires CHECKPOINT=/path/to/act_dir (or $TRIMMED_CKPT)" >&2
  exit 1
fi

run_logged residual_rl_sim "${ARGS[@]}"

echo
echo "Weights → $OUTPUT_DIR"
echo "Re-run with RESIDUAL_CKPT=$OUTPUT_DIR to warm-start."
if [[ "$SAVE_REPLAY" == "1" || "$SAVE_REPLAY" == "true" || "$SAVE_REPLAY" == "yes" ]]; then
  echo "Sim episodes → data/datasets/$REPLAY_DATASET"
  echo "On real arm: DATASET_NAME=$REPLAY_DATASET EPISODE=0 bash scripts/12_replay.sh"
fi
