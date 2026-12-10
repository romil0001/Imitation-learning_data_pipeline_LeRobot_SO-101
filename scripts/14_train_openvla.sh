#!/usr/bin/env bash
# Fine-tune OpenVLA-OFT on the converted LeRobot dataset via lerobot-train + PEFT LoRA.
# Requires NVIDIA CUDA. Mac MPS/CPU are unsupported for this 7B fine-tune.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=scripts/_common.sh
source "$ROOT/scripts/_common.sh"
require_conda_lerobot

DATASET_NAME="${DATASET_NAME:-so101_bag_clip_bowl}"
LEROBOT_ROOT="${LEROBOT_ROOT:-$ROOT/data/lerobot/$DATASET_NAME}"
REPO_ID="${REPO_ID:-local/$DATASET_NAME}"
JOB_NAME="${JOB_NAME:-openvla_${DATASET_NAME}}"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT/outputs/train/$JOB_NAME}"
STEPS="${STEPS:-20000}"
BATCH_SIZE="${BATCH_SIZE:-}"
# Local converted OpenVLA-7B LeRobot checkpoint (plugin convert_checkpoint --base).
BASE_POLICY="${BASE_POLICY:-$ROOT/outputs/checkpoints/openvla-7b}"
DEVICE="${DEVICE:-$(detect_torch_device)}"
PEFT_R="${PEFT_R:-32}"

if [[ "$DEVICE" != "cuda" ]]; then
  echo "OpenVLA fine-tuning requires NVIDIA CUDA (got device=$DEVICE)." >&2
  echo "Convert on Mac if needed: bash scripts/13_convert_lerobot.sh" >&2
  echo "Then run this script on a CUDA machine." >&2
  exit 1
fi

if [[ ! -d "$LEROBOT_ROOT/meta" ]]; then
  echo "Missing converted dataset at $LEROBOT_ROOT" >&2
  echo "Run first: bash scripts/13_convert_lerobot.sh" >&2
  exit 1
fi

if [[ ! -d "$BASE_POLICY" ]]; then
  echo "Missing OpenVLA base policy at BASE_POLICY=$BASE_POLICY" >&2
  echo "Install the LeRobot OpenVLA-OFT plugin, then convert once, e.g.:" >&2
  echo "  python -m lerobot_policy_openvla_oft.convert_checkpoint --base \\" >&2
  echo "    --repo-id openvla/openvla-7b --output-dir $ROOT/outputs/checkpoints/openvla-7b" >&2
  exit 1
fi

BATCH_SIZE="${BATCH_SIZE:-8}"

echo "============================================================"
echo " OpenVLA-OFT FINE-TUNE (LoRA)"
echo " Dataset:  $LEROBOT_ROOT  (repo_id=$REPO_ID)"
echo " Base:     $BASE_POLICY"
echo " Device:   $DEVICE  batch=$BATCH_SIZE  steps=$STEPS  peft.r=$PEFT_R"
echo " Output:   $OUTPUT_DIR"
echo "============================================================"
confirm_continue

if ! command -v lerobot-train >/dev/null 2>&1; then
  LERO_TRAIN="$(conda_lerobot_python)"
  LERO_TRAIN="${LERO_TRAIN%/python}/lerobot-train"
  if [[ ! -x "$LERO_TRAIN" ]]; then
    echo "lerobot-train not found. Re-run env/setup_env.sh with a LeRobot that includes training." >&2
    exit 1
  fi
else
  LERO_TRAIN="lerobot-train"
fi

# lerobot-train refuses to start if output_dir already exists and resume is false.
if [[ -d "$OUTPUT_DIR" ]]; then
  if [[ -z "$(ls -A "$OUTPUT_DIR")" ]]; then
    rmdir "$OUTPUT_DIR"
  else
    echo "Output directory already has a run: $OUTPUT_DIR" >&2
    echo "Use a new folder: OUTPUT_DIR=$ROOT/outputs/train/${JOB_NAME}_2 bash scripts/14_train_openvla.sh" >&2
    echo "Or resume that run with lerobot-train --resume=true --config_path=.../checkpoints/last/pretrained_model/train_config.json" >&2
    exit 1
  fi
fi

# Camera rename map (same defaults as SmolVLA; OpenVLA-OFT expects camera1/2/…).
CAMERAS_NORM="${CAMERAS:-}"
CAMERAS_NORM="${CAMERAS_NORM// /}"
if [[ -n "${RENAME_MAP:-}" ]]; then
  EMPTY_CAMERAS="${EMPTY_CAMERAS:-1}"
  echo "Cameras: custom RENAME_MAP (empty_cameras=$EMPTY_CAMERAS)"
elif [[ "${WRIST_ONLY:-0}" == "1" ]]; then
  RENAME_MAP="{\"observation.images.wrist\":\"observation.images.camera1\"}"
  EMPTY_CAMERAS="${EMPTY_CAMERAS:-2}"
  echo "Cameras: wrist-only (empty_cameras=$EMPTY_CAMERAS)"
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
run_logged train_openvla "$LERO_TRAIN" \
  --policy.path="$BASE_POLICY" \
  --dataset.repo_id="$REPO_ID" \
  --dataset.root="$LEROBOT_ROOT" \
  --batch_size="$BATCH_SIZE" \
  --steps="$STEPS" \
  --output_dir="$OUTPUT_DIR" \
  --job_name="$JOB_NAME" \
  --policy.device="$DEVICE" \
  --policy.push_to_hub=false \
  --peft.method_type=LORA \
  --peft.r="$PEFT_R" \
  --policy.empty_cameras="$EMPTY_CAMERAS" \
  --rename_map="$RENAME_MAP" \
  --wandb.enable=false \
  --num_workers=0 \
  --save_freq="$SAVE_FREQ"

echo
echo "Checkpoints under $OUTPUT_DIR/checkpoints/*/pretrained_model"
echo "Eval: python -m so101 eval --policy openvla --checkpoint $OUTPUT_DIR"
echo "Hybrid: python -m so101 eval --policy hybrid --policy-base openvla --checkpoint $OUTPUT_DIR"
