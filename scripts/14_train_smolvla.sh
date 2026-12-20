#!/usr/bin/env bash
# Fine-tune SmolVLA on the converted LeRobot dataset via lerobot-train.
# Prefer a NVIDIA GPU. Mac MPS may work at batch_size=1 but will be very slow.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=scripts/_common.sh
source "$ROOT/scripts/_common.sh"
require_conda_lerobot

DATASET_NAME="${DATASET_NAME:-so101_bag_clip_bowl}"
LEROBOT_ROOT="${LEROBOT_ROOT:-$ROOT/data/lerobot/$DATASET_NAME}"
REPO_ID="${REPO_ID:-local/$DATASET_NAME}"
JOB_NAME="${JOB_NAME:-smolvla_${DATASET_NAME}}"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT/outputs/train/$JOB_NAME}"
STEPS="${STEPS:-20000}"
BATCH_SIZE="${BATCH_SIZE:-}"
BASE_POLICY="${BASE_POLICY:-lerobot/smolvla_base}"
DEVICE="${DEVICE:-$(detect_torch_device)}"

if [[ ! -d "$LEROBOT_ROOT/meta" ]]; then
  echo "Missing converted dataset at $LEROBOT_ROOT" >&2
  echo "Run first: bash scripts/13_convert_lerobot.sh" >&2
  exit 1
fi

if [[ -z "$BATCH_SIZE" ]]; then
  if [[ "$DEVICE" == "cuda" ]]; then
    BATCH_SIZE=8
  elif [[ "$DEVICE" == "mps" ]]; then
    BATCH_SIZE=1
  else
    BATCH_SIZE=1
  fi
fi

echo "============================================================"
echo " SmolVLA FINE-TUNE"
echo " Dataset:  $LEROBOT_ROOT  (repo_id=$REPO_ID)"
echo " Base:     $BASE_POLICY"
echo " Device:   $DEVICE  batch=$BATCH_SIZE  steps=$STEPS"
echo " Output:   $OUTPUT_DIR"
echo "============================================================"
if [[ "$DEVICE" != "cuda" ]]; then
  echo "Warning: SmolVLA training is intended for CUDA. MPS/CPU will be slow."
fi
confirm_continue

if ! command -v lerobot-train >/dev/null 2>&1; then
  LERO_TRAIN="$(conda_lerobot_python)"
  LERO_TRAIN="${LERO_TRAIN%/python}/lerobot-train"
  if [[ ! -x "$LERO_TRAIN" ]]; then
    echo "lerobot-train not found. Re-run env/setup_env.sh with a LeRobot that includes SmolVLA." >&2
    exit 1
  fi
else
  LERO_TRAIN="lerobot-train"
fi

# lerobot-train refuses to start if output_dir already exists and resume is false.
# This script used to mkdir the dir first, which made every run fail immediately.
if [[ -d "$OUTPUT_DIR" ]]; then
  if [[ -z "$(ls -A "$OUTPUT_DIR")" ]]; then
    rmdir "$OUTPUT_DIR"
  else
    echo "Output directory already has a run: $OUTPUT_DIR" >&2
    echo "Use a new folder: OUTPUT_DIR=$ROOT/outputs/train/${JOB_NAME}_2 bash scripts/14_train_smolvla.sh" >&2
    echo "Or resume that run with lerobot-train --resume=true --config_path=.../checkpoints/last/pretrained_model/train_config.json" >&2
    exit 1
  fi
fi
# SmolVLA base expects camera1/camera2/camera3.
# Default: wrist+overhead → camera1/2, pad camera3.
# Wrist-only: WRIST_ONLY=1 maps wrist→camera1 and pads two empty cams.
# Wrist+base: CAMERAS=wrist,base or WRIST_BASE=1 → camera1/2, pad camera3.
CAMERAS_NORM="${CAMERAS:-}"
CAMERAS_NORM="${CAMERAS_NORM// /}"
if [[ -n "${RENAME_MAP:-}" ]]; then
  EMPTY_CAMERAS="${EMPTY_CAMERAS:-1}"
  echo "Cameras: custom RENAME_MAP (empty_cameras=$EMPTY_CAMERAS)"
elif [[ "${WRIST_ONLY:-0}" == "1" ]]; then
  RENAME_MAP="{\"observation.images.wrist\":\"observation.images.camera1\"}"
  EMPTY_CAMERAS="${EMPTY_CAMERAS:-2}"
  echo "Cameras: wrist-only (empty_cameras=$EMPTY_CAMERAS)"
elif [[ "$CAMERAS_NORM" == "wrist,overhead,base" || "$CAMERAS_NORM" == "all" ]]; then
  RENAME_MAP="{\"observation.images.wrist\":\"observation.images.camera1\",\"observation.images.overhead\":\"observation.images.camera2\",\"observation.images.base\":\"observation.images.camera3\"}"
  EMPTY_CAMERAS="${EMPTY_CAMERAS:-0}"
  echo "Cameras: all 3 (wrist+overhead+base, empty_cameras=$EMPTY_CAMERAS)"
elif [[ "${WRIST_BASE:-0}" == "1" || "$CAMERAS_NORM" == "wrist,base" ]]; then
  RENAME_MAP="{\"observation.images.wrist\":\"observation.images.camera1\",\"observation.images.base\":\"observation.images.camera2\"}"
  EMPTY_CAMERAS="${EMPTY_CAMERAS:-1}"
  echo "Cameras: wrist+base (empty_cameras=$EMPTY_CAMERAS)"
else
  RENAME_MAP="{\"observation.images.wrist\":\"observation.images.camera1\",\"observation.images.overhead\":\"observation.images.camera2\"}"
  EMPTY_CAMERAS="${EMPTY_CAMERAS:-1}"
  echo "Cameras: wrist+overhead (empty_cameras=$EMPTY_CAMERAS)"
fi
SAVE_FREQ="${SAVE_FREQ:-5000}"
run_logged train_smolvla "$LERO_TRAIN" \
  --policy.path="$BASE_POLICY" \
  --dataset.repo_id="$REPO_ID" \
  --dataset.root="$LEROBOT_ROOT" \
  --batch_size="$BATCH_SIZE" \
  --steps="$STEPS" \
  --output_dir="$OUTPUT_DIR" \
  --job_name="$JOB_NAME" \
  --policy.device="$DEVICE" \
  --policy.push_to_hub=false \
  --policy.empty_cameras="$EMPTY_CAMERAS" \
  --rename_map="$RENAME_MAP" \
  --wandb.enable=false \
  --num_workers=0 \
  --save_freq="$SAVE_FREQ"

echo
echo "Checkpoints under $OUTPUT_DIR/checkpoints/*/pretrained_model"
echo "Hybrid eval: bash scripts/15_eval_hybrid.sh"
