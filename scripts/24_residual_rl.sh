#!/usr/bin/env bash
# Train residual SAC on the same hybrid stack as eval:
#   ACT base + hybrid_grasp.yaml depth close + dense depth reward.
#
# Same env format as hybrid eval:
#   YES=1 INTERACTIVE=0 \
#     DATASET_NAME=so101_bag_clip_bowl_trimmed \
#     POLICY_BASE=act \
#     POLICY_PATH=$PWD/outputs/train/act_so101_bag_clip_bowl_trimmed \
#     GRASP_CONFIG=$PWD/config/hybrid_grasp.yaml \
#     CONTROL_MODE=act25 \
#     CONFIG=$PWD/config/residual_rl.yaml \
#     OUTPUT_DIR=$PWD/outputs/train/residual_rl_act \
#     bash scripts/24_residual_rl.sh
#
# Follower + Omen RGB-D required. Leader OFF.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=scripts/_common.sh
source "$ROOT/scripts/_common.sh"
require_conda_lerobot
load_ports
require_follower_port_exists
load_camera

DATASET_NAME="${DATASET_NAME:-so101_bag_clip_bowl_trimmed}"
POLICY_BASE="${POLICY_BASE:-act}"
POLICY="${POLICY:-$POLICY_BASE}"
GRASP_CONFIG="${GRASP_CONFIG:-$ROOT/config/hybrid_grasp.yaml}"
CONTROL_MODE="${CONTROL_MODE:-act25}"
[[ "$CONTROL_MODE" == "smooth" ]] && CONTROL_MODE=act25

if [[ -z "${POLICY_PATH:-}" ]]; then
  if [[ -d "$ROOT/outputs/train/act_${DATASET_NAME}" ]]; then
    POLICY_PATH="$ROOT/outputs/train/act_${DATASET_NAME}"
  elif [[ -d "$ROOT/outputs/train/act_${DATASET_NAME}_v2" ]]; then
    POLICY_PATH="$ROOT/outputs/train/act_${DATASET_NAME}_v2"
  else
    POLICY_PATH="$ROOT/outputs/train/act_so101_bag_clip_bowl"
  fi
fi

CONFIG="${CONFIG:-$ROOT/config/residual_rl.yaml}"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT/outputs/train/residual_rl_act}"
NUM_EPISODES="${NUM_EPISODES:-20}"
DURATION="${DURATION:-45}"
RESIDUAL_CKPT="${RESIDUAL_CKPT:-}"

RECIPE=""
N_ACTION_STEPS=""
case "$CONTROL_MODE" in
  act25)
    RECIPE="$ROOT/config/recipes/act25.yaml"
    N_ACTION_STEPS=25
    ;;
  reactive)
    N_ACTION_STEPS=1
    ;;
  *)
    N_ACTION_STEPS=25
    ;;
esac

if [[ ! -d "$POLICY_PATH" ]]; then
  echo "No ACT checkpoint at $POLICY_PATH" >&2
  exit 1
fi
if [[ ! -f "$GRASP_CONFIG" ]]; then
  echo "No grasp config at $GRASP_CONFIG" >&2
  exit 1
fi

echo "============================================================"
echo " residual-rl TRAIN — same hybrid stack as eval"
echo " - Power ON:  FOLLOWER bus + 12V + USB"
echo " - Leader can be OFF"
echo " - Omen: omen\\run_publish.bat must be streaming"
echo "============================================================"
echo "Policy:   $POLICY_BASE  ($POLICY_PATH)"
echo "Grasp:    $GRASP_CONFIG"
echo "Residual: ${RESIDUAL_CKPT:-'(train from scratch)'} → $OUTPUT_DIR"
echo "Control:  $CONTROL_MODE  (n_action_steps=${N_ACTION_STEPS})"
echo "Config:   $CONFIG"
echo "Episodes: $NUM_EPISODES × ${DURATION}s"
echo "Follower: $FOLLOWER_PORT ($FOLLOWER_ID)"
echo "Camera:   ${CAMERA_NAMES:-$CAMERA_NAME} backend=$CAMERA_BACKEND zmq=${ZMQ_HOST:-}:${ZMQ_PORT:-}"
echo "Keys:     Space/e = end episode   A/q = quit"
confirm_continue

export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
ARGS=(
  "$(conda_lerobot_python)" -m so101 residual-rl
  --dataset="$DATASET_NAME"
  --checkpoint="$POLICY_PATH"
  --policy="$POLICY"
  --output-dir="$OUTPUT_DIR"
  --config="$CONFIG"
  --grasp-config="$GRASP_CONFIG"
  --num-episodes="$NUM_EPISODES"
  --duration="$DURATION"
  --n-action-steps="$N_ACTION_STEPS"
  --yes
)
if [[ -n "$RECIPE" && -f "$RECIPE" ]]; then
  ARGS+=(--recipe="$RECIPE")
fi
if [[ -n "$RESIDUAL_CKPT" ]]; then
  ARGS+=(--residual-checkpoint="$RESIDUAL_CKPT")
fi
run_logged residual_rl "${ARGS[@]}"

echo
echo "Eval (same format as hybrid):"
echo "  YES=1 INTERACTIVE=0 \\"
echo "    DATASET_NAME=$DATASET_NAME \\"
echo "    POLICY=residual-rl POLICY_BASE=$POLICY_BASE \\"
echo "    POLICY_PATH=$POLICY_PATH \\"
echo "    RESIDUAL_CKPT=$OUTPUT_DIR \\"
echo "    GRASP_CONFIG=$GRASP_CONFIG \\"
echo "    CONTROL_MODE=$CONTROL_MODE \\"
echo "    bash scripts/11_eval_act.sh"
