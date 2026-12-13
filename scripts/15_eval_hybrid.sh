#!/usr/bin/env bash
# Eval launcher (hybrid-oriented defaults): pick policy/checkpoint interactively.
# For depth-grasp hybrid: choose policy=hybrid, then ACT or SmolVLA as base.
# Skip prompts: INTERACTIVE=0 POLICY=hybrid POLICY_BASE=act POLICY_PATH=...
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=scripts/_common.sh
source "$ROOT/scripts/_common.sh"
# shellcheck source=scripts/_eval_prompt.sh
source "$ROOT/scripts/_eval_prompt.sh"
require_conda_lerobot
load_ports
require_follower_port_exists
ensure_dashboard
load_camera

DATASET_NAME="${DATASET_NAME:-so101_bag_clip_bowl}"
POLICY="${POLICY:-hybrid}"
POLICY_BASE="${POLICY_BASE:-act}"
if [[ "$POLICY" == "hybrid" ]]; then
  if [[ "$POLICY_BASE" == "act" || "$POLICY_BASE" == "act-jax" ]]; then
    POLICY_PATH="${POLICY_PATH:-$ROOT/outputs/train/act_${DATASET_NAME}}"
  elif [[ "$POLICY_BASE" == "smolvla" ]]; then
    JOB_NAME="${JOB_NAME:-smolvla_${DATASET_NAME}}"
    POLICY_PATH="${POLICY_PATH:-$ROOT/outputs/train/$JOB_NAME}"
  else
    POLICY_PATH="${POLICY_PATH:-$ROOT/outputs/train/${POLICY_BASE}_${DATASET_NAME}}"
  fi
elif [[ "$POLICY" == "smolvla" ]]; then
  JOB_NAME="${JOB_NAME:-smolvla_${DATASET_NAME}}"
  POLICY_PATH="${POLICY_PATH:-$ROOT/outputs/train/$JOB_NAME}"
else
  POLICY_PATH="${POLICY_PATH:-$ROOT/outputs/train/act_${DATASET_NAME}}"
fi
DURATION="${DURATION:-60}"
if [[ -z "${PROTOCOL+x}" ]]; then
  PROTOCOL="$ROOT/config/eval/bag_clip_in_bowl.yaml"
fi
N_TRIALS="${N_TRIALS:-}"
GRASP_CONFIG="${GRASP_CONFIG:-$ROOT/config/hybrid_grasp.yaml}"
TASK="${TASK:-}"

prompt_eval_options

echo "============================================================"
if [[ "$POLICY" == "hybrid" ]]; then
  echo " HYBRID EVAL — ${POLICY_BASE} + depth grasp"
else
  echo " EVAL — policy=${POLICY}"
fi
echo " - Power ON:  FOLLOWER bus + 12V + USB"
echo " - Leader can be OFF"
echo " - Omen: omen\\run_publish.bat must stream RGB+depth"
echo "============================================================"
if [[ "$POLICY" == "hybrid" ]]; then
  echo "Base:     $POLICY_BASE"
fi
echo "Policy:   $POLICY_PATH"
if [[ "$POLICY" == "hybrid" ]]; then
  echo "Grasp:    $GRASP_CONFIG"
fi
echo "Follower: $FOLLOWER_PORT ($FOLLOWER_ID)"
echo "Camera:   ${CAMERA_NAMES:-$CAMERA_NAME} backend=$CAMERA_BACKEND zmq=${ZMQ_HOST:-}:${ZMQ_PORT:-}"
if [[ "${EVAL_MODE}" == "protocol" && -n "${PROTOCOL:-}" ]]; then
  echo "Protocol: $PROTOCOL"
else
  echo "Duration: ${DURATION}s (unscored)"
fi
confirm_continue

export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
EVAL_ARGS=(
  "$(conda_lerobot_python)" -m so101 eval
  --dataset="$DATASET_NAME"
  --checkpoint="$POLICY_PATH"
  --policy="$POLICY"
  --yes
)
if [[ "$POLICY" == "hybrid" ]]; then
  EVAL_ARGS+=(--policy-base="$POLICY_BASE" --grasp-config="$GRASP_CONFIG")
fi
if [[ -n "$TASK" ]]; then
  EVAL_ARGS+=(--task="$TASK")
fi
if [[ "${EVAL_MODE}" == "protocol" && -n "${PROTOCOL:-}" ]]; then
  EVAL_ARGS+=(--protocol="$PROTOCOL")
  if [[ -n "$N_TRIALS" ]]; then
    EVAL_ARGS+=(--n-trials="$N_TRIALS")
  fi
else
  EVAL_ARGS+=(--duration="$DURATION")
fi
_eval_append_control_flags
if ((${#EXTRA_EVAL_FLAGS[@]})); then
  EVAL_ARGS+=("${EXTRA_EVAL_FLAGS[@]}")
fi
run_logged eval_hybrid "${EVAL_ARGS[@]}"
