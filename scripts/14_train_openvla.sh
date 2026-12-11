#!/usr/bin/env bash
# Fine-tune OpenVLA-OFT on the converted LeRobot dataset via lerobot-train + PEFT LoRA.
# Prefer NVIDIA CUDA. Mac MPS may start at batch_size=1 but 7B LoRA often OOMs or is extremely slow.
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

if [[ -z "$BATCH_SIZE" ]]; then
  if [[ "$DEVICE" == "cuda" ]]; then
    BATCH_SIZE=8
  else
    BATCH_SIZE=1
  fi
fi

echo "============================================================"
echo " OpenVLA-OFT FINE-TUNE (LoRA)"
echo " Dataset:  $LEROBOT_ROOT  (repo_id=$REPO_ID)"
echo " Base:     $BASE_POLICY"
echo " Device:   $DEVICE  batch=$BATCH_SIZE  steps=$STEPS  peft.r=$PEFT_R"
echo " Output:   $OUTPUT_DIR"
echo "============================================================"
if [[ "$DEVICE" != "cuda" ]]; then
  echo "Warning: OpenVLA-7B LoRA is intended for CUDA. On $DEVICE expect OOM or very slow runs."
  # Default MPS watermark (~20 GiB) OOMs mid-step; allow using more unified memory.
  export PYTORCH_MPS_HIGH_WATERMARK_RATIO="${PYTORCH_MPS_HIGH_WATERMARK_RATIO:-0.0}"
  echo "Using PYTORCH_MPS_HIGH_WATERMARK_RATIO=$PYTORCH_MPS_HIGH_WATERMARK_RATIO"
fi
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

# OpenVLA-OFT takes feature names from the LeRobot dataset (wrist/overhead/…).
# Do not apply SmolVLA's camera1/camera2 rename_map unless RENAME_MAP is set explicitly.
CAMERAS_NORM="${CAMERAS:-}"
CAMERAS_NORM="${CAMERAS_NORM// /}"
TRAIN_ARGS=(
  --policy.path="$BASE_POLICY"
  --dataset.repo_id="$REPO_ID"
  --dataset.root="$LEROBOT_ROOT"
  --batch_size="$BATCH_SIZE"
  --steps="$STEPS"
  --output_dir="$OUTPUT_DIR"
  --job_name="$JOB_NAME"
  --policy.device="$DEVICE"
  --policy.push_to_hub=false
  --peft.method_type=LORA
  --peft.r="$PEFT_R"
  --wandb.enable=false
  --num_workers=0
  --save_freq="${SAVE_FREQ:-5000}"
)
if [[ -n "${RENAME_MAP:-}" ]]; then
  echo "Cameras: custom RENAME_MAP"
  TRAIN_ARGS+=(--rename_map="$RENAME_MAP")
elif [[ "${WRIST_ONLY:-0}" == "1" ]]; then
  echo "Cameras: wrist-only (dataset feature names; no rename)"
elif [[ "${WRIST_BASE:-0}" == "1" || "$CAMERAS_NORM" == "wrist,base" ]]; then
  echo "Cameras: wrist+base (dataset feature names; no rename)"
else
  echo "Cameras: dataset image keys as-is (typically wrist+overhead)"
fi
run_logged train_openvla "$LERO_TRAIN" "${TRAIN_ARGS[@]}"

echo
echo "Checkpoints under $OUTPUT_DIR/checkpoints/*/pretrained_model"
echo "Eval: python -m so101 eval --policy openvla --checkpoint $OUTPUT_DIR"
echo "Hybrid: python -m so101 eval --policy hybrid --policy-base openvla --checkpoint $OUTPUT_DIR"
