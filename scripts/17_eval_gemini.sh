#!/usr/bin/env bash
# Gemini free-tier high-level planner + SmolVLA joints.
# Requires: export GEMINI_API_KEY=...  (Google AI Studio; never commit the key)
# Skip prompts: INTERACTIVE=0 CHECKPOINT=... DURATION=60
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

# Prefer project .env without overriding an already-exported key.
if [[ -z "${GEMINI_API_KEY:-}" && -f "$ROOT/.env" ]]; then
  # shellcheck disable=SC1091
  set -a
  # shellcheck source=/dev/null
  source "$ROOT/.env"
  set +a
fi

if [[ -z "${GEMINI_API_KEY:-}" ]]; then
  echo "GEMINI_API_KEY is not set." >&2
  echo "  Put it in .env or: export GEMINI_API_KEY='...'   # https://aistudio.google.com/apikey" >&2
  exit 1
fi

DATASET_NAME="${DATASET_NAME:-so101_bag_clip_bowl}"
POLICY="${POLICY:-gemini}"
POLICY_BASE="${POLICY_BASE:-smolvla}"
JOB_NAME="${JOB_NAME:-smolvla_${DATASET_NAME}}"
if [[ -d "$ROOT/outputs/train/smolvla_${DATASET_NAME}_v2" ]]; then
  POLICY_PATH="${POLICY_PATH:-$ROOT/outputs/train/smolvla_${DATASET_NAME}_v2}"
else
  POLICY_PATH="${POLICY_PATH:-$ROOT/outputs/train/$JOB_NAME}"
fi
DURATION="${DURATION:-60}"
if [[ -z "${PROTOCOL+x}" ]]; then
  PROTOCOL="$ROOT/config/eval/bag_clip_in_bowl.yaml"
fi
N_TRIALS="${N_TRIALS:-}"
GEMINI_CONFIG="${GEMINI_CONFIG:-$ROOT/config/gemini_hl.yaml}"
TASK="${TASK:-}"

prompt_eval_options

echo "============================================================"
echo " GEMINI HL EVAL — SmolVLA joints + Gemini task text (free API)"
echo " - Power ON:  FOLLOWER bus + 12V + USB"
echo " - Leader can be OFF"
echo " - Omen: omen\\run_publish.bat must stream RGB(+depth)"
echo " - GEMINI_API_KEY is set"
echo "============================================================"
echo "Base:     smolvla"
echo "Policy:   $POLICY_PATH"
echo "Gemini:   $GEMINI_CONFIG"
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
  --policy=gemini
  --policy-base=smolvla
  --gemini-config="$GEMINI_CONFIG"
  --yes
)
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
run_logged eval_gemini "${EVAL_ARGS[@]}"
