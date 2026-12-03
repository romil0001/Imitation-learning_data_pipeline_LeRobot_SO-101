#!/usr/bin/env bash
# Demo-SCORE-style filter: keep top keep-frac demos by proximity to eval-success starts.
# Requires a trimmed (or QA) train set and optionally so101_bag_clip_bowl_eval successes.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=scripts/_common.sh
source "$ROOT/scripts/_common.sh"
require_conda_lerobot

DATASET_NAME="${DATASET_NAME:-so101_bag_clip_bowl_trimmed}"
EVAL_DATASET="${EVAL_DATASET:-so101_bag_clip_bowl_eval}"
OUTPUT_DATASET="${OUTPUT_DATASET:-${DATASET_NAME}_demo_score}"
KEEP_FRAC="${KEEP_FRAC:-0.75}"

if [[ ! -f "$ROOT/data/datasets/$DATASET_NAME/meta.json" ]]; then
  echo "Missing data/datasets/$DATASET_NAME — run bash scripts/27_qa_trim.sh first" >&2
  exit 1
fi

export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
PY="$(conda_lerobot_python)"

ARGS=(--dataset="$DATASET_NAME" --output-dataset="$OUTPUT_DATASET" --keep-frac="$KEEP_FRAC")
if [[ -f "$ROOT/data/datasets/$EVAL_DATASET/meta.json" ]]; then
  ARGS+=(--eval-dataset="$EVAL_DATASET")
else
  echo "No eval successes at $EVAL_DATASET — scoring by gripper-cycle only"
  ARGS+=(--eval-dataset="")
fi

echo "============================================================"
echo " Demo-SCORE filter"
echo " Train:  $DATASET_NAME"
echo " Eval:   $EVAL_DATASET"
echo " Out:    $OUTPUT_DATASET  keep_frac=$KEEP_FRAC"
echo "============================================================"
"$PY" -m so101 demo-score "${ARGS[@]}"

echo
echo "Retrain: DATASET_NAME=$OUTPUT_DATASET bash scripts/10_train_act.sh"
