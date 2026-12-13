#!/usr/bin/env bash
# Distill phase-mix (ACT + residual + depth-grasp) into a teacher dataset, then
# optionally BC-train one ACT on those rollouts.
# Collect:  bash scripts/26_distill_phase_mix.sh
# Train:    TRAIN=1 bash scripts/26_distill_phase_mix.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=scripts/_common.sh
source "$ROOT/scripts/_common.sh"
require_conda_lerobot
load_ports
require_follower_port_exists
load_camera

DATASET_NAME="${DATASET_NAME:-so101_bag_clip_bowl}"
DISTILL_DATASET="${DISTILL_DATASET:-${DATASET_NAME}_phase_mix_distill}"
POLICY_PATH="${POLICY_PATH:-$ROOT/outputs/train/act_so101_bag_clip_bowl_v2}"
RESIDUAL_CKPT="${RESIDUAL_CKPT:-$ROOT/outputs/train/phase_mix_act_rgb}"
GRASP_CONFIG="${GRASP_CONFIG:-$ROOT/config/hybrid_grasp.yaml}"
NUM_EPISODES="${NUM_EPISODES:-20}"
DURATION="${DURATION:-60}"
TRAIN="${TRAIN:-0}"
STEPS="${STEPS:-20000}"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT/outputs/train/act_${DISTILL_DATASET}}"

if [[ ! -d "$POLICY_PATH" ]]; then
  echo "No ACT checkpoint at $POLICY_PATH" >&2
  exit 1
fi

echo "============================================================"
echo " DISTILL phase-mix → teacher dataset"
echo " Base ACT:   $POLICY_PATH"
echo " Residual:   $RESIDUAL_CKPT"
echo " Dest:       data/datasets/$DISTILL_DATASET"
echo " Episodes:   $NUM_EPISODES × ${DURATION}s"
echo "============================================================"
echo "Keys: C=save teacher episode  B=discard  A=quit"
echo "Omen must stream RGB-D. Leader OFF."
confirm_continue

export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
run_logged distill_collect \
  "$(conda_lerobot_python)" -m so101 distill \
  --dataset="$DATASET_NAME" \
  --distill-dataset="$DISTILL_DATASET" \
  --checkpoint="$POLICY_PATH" \
  --residual-checkpoint="$RESIDUAL_CKPT" \
  --grasp-config="$GRASP_CONFIG" \
  --policy=phase-mix \
  --num-episodes="$NUM_EPISODES" \
  --duration="$DURATION" \
  --yes

if [[ "$TRAIN" == "1" ]]; then
  echo
  echo "Training distilled ACT on $DISTILL_DATASET → $OUTPUT_DIR"
  DATASET_NAME="$DISTILL_DATASET" OUTPUT_DIR="$OUTPUT_DIR" STEPS="$STEPS" \
    bash "$ROOT/scripts/10_train_act.sh"
  echo
  echo "Eval distilled ACT:"
  echo "  python -m so101 eval --policy act --checkpoint=$OUTPUT_DIR --duration=60 -y"
else
  echo
  echo "Collect done. Train with:"
  echo "  TRAIN=1 DISTILL_DATASET=$DISTILL_DATASET bash scripts/26_distill_phase_mix.sh"
  echo "  # or: DATASET_NAME=$DISTILL_DATASET bash scripts/10_train_act.sh"
fi
