#!/usr/bin/env bash
# Idle-trim teleop demos into data/datasets/<name>_trimmed/.
# Prints strict QA, then writes a trimmed corpus (keeps cycle-failing eps so you
# can train while recollecting). Excludes distill / pseudo_dagger sources.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=scripts/_common.sh
source "$ROOT/scripts/_common.sh"
require_conda_lerobot

DATASET_NAME="${DATASET_NAME:-so101_bag_clip_bowl}"
OUTPUT_DATASET="${OUTPUT_DATASET:-${DATASET_NAME}_trimmed}"
PROTOCOL="${PROTOCOL:-$ROOT/config/eval/bag_clip_in_bowl.yaml}"

export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
PY="$(conda_lerobot_python)"

echo "============================================================"
echo " QA report (strict grasp/release/home)"
echo " Dataset: $DATASET_NAME"
echo "============================================================"
"$PY" -m so101 qa \
  --dataset="$DATASET_NAME" \
  --protocol="$PROTOCOL" || true

echo
echo "============================================================"
echo " Write idle-trimmed corpus → $OUTPUT_DATASET"
echo " (keep failing cycle QA; drop distill/pseudo_dagger sources)"
echo "============================================================"
"$PY" -m so101 qa \
  --dataset="$DATASET_NAME" \
  --protocol="$PROTOCOL" \
  --write-filtered \
  --keep-failing \
  --allow-start-closed \
  --allow-no-grasp \
  --allow-no-release \
  --duration-min=12 \
  --duration-max=55 \
  --home-tol=999 \
  --output-dataset="$OUTPUT_DATASET"

echo
echo "Next: bash scripts/28_train_act_trimmed.sh"
echo "Recollect until: python -m so101 qa --dataset $DATASET_NAME  shows many passes."
echo "Docs: docs/data_quality.md"
