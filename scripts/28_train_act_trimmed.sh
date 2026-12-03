#!/usr/bin/env bash
# Train ACT on the idle-trimmed QA corpus (default so101_bag_clip_bowl_trimmed).
# Run scripts/27_qa_trim.sh first. Does not use distill or pseudo-dagger data.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=scripts/_common.sh
source "$ROOT/scripts/_common.sh"

DATASET_NAME="${DATASET_NAME:-so101_bag_clip_bowl_trimmed}"
JOB_NAME="${JOB_NAME:-act_${DATASET_NAME}}"

if [[ ! -f "$ROOT/data/datasets/$DATASET_NAME/meta.json" ]]; then
  echo "Missing data/datasets/$DATASET_NAME — run: bash scripts/27_qa_trim.sh" >&2
  exit 1
fi

echo "============================================================"
echo " ACT train on trimmed demos"
echo " Dataset: $DATASET_NAME"
echo " Job:     $JOB_NAME"
echo " Skip:    distill / pseudo_dagger (excluded at trim time)"
echo "============================================================"

export DATASET_NAME JOB_NAME
bash "$ROOT/scripts/10_train_act.sh"
