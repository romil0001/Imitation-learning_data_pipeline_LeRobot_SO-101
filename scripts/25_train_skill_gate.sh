#!/usr/bin/env bash
# Fit the phase router on demonstration wrist depth + joints.
# Does not replace ACT. Depth-grasp remains the contact expert.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=scripts/_common.sh
source "$ROOT/scripts/_common.sh"
require_conda_lerobot

DATASET_NAME="${DATASET_NAME:-so101_bag_clip_bowl}"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT/outputs/train/skill_gate}"
STEPS="${STEPS:-400}"

export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
echo "Skill gate  dataset=$DATASET_NAME  out=$OUTPUT_DIR  steps=$STEPS"
"$(conda_lerobot_python)" - <<PY
from pathlib import Path
from so101.rl.skill_gate import SkillGateConfig, train_skill_gate

root = Path("$ROOT")
cfg = SkillGateConfig(far_enter_mm=1000.0, near_enter_mm=105.0, gripper_closed=1.0)
train_skill_gate(
    root / "data" / "datasets" / "$DATASET_NAME",
    Path("$OUTPUT_DIR"),
    cfg,
    steps=int("$STEPS"),
)
note = Path("$OUTPUT_DIR") / "DISTILL.txt"
note.write_text(
    "Router is the scaffold. Depth-grasp stays the contact expert.\\n"
    "Next distillation step (not run here): roll out phase-mix, log images+mixture\\n"
    "actions, and fine-tune one ACT on those targets so eval is a single network.\\n"
    "Until that checkpoint exists, eval stays: ACT + this gate + depth-grasp.\\n"
)
print(f"Wrote {note}")
PY
