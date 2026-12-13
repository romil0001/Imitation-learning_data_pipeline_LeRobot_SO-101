#!/usr/bin/env bash
# Run a trained policy on the follower. Interactive menu by default (TTY).
# Skip menu: INTERACTIVE=0 POLICY=act POLICY_PATH=... bash scripts/11_eval_act.sh
# Unscored timed: EVAL_MODE=timed DURATION=60  or PROTOCOL=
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

# Legacy env defaults before menu (menu overwrites when interactive)
DATASET_NAME="${DATASET_NAME:-so101_bag_clip_bowl}"
POLICY="${POLICY:-act}"
JOB_NAME="${JOB_NAME:-act_${DATASET_NAME}}"
POLICY_PATH="${POLICY_PATH:-$ROOT/outputs/train/$JOB_NAME}"
DURATION="${DURATION:-60}"
# PROTOCOL default only if unset; empty string means timed
if [[ -z "${PROTOCOL+x}" ]]; then
  PROTOCOL="$ROOT/config/eval/bag_clip_in_bowl.yaml"
fi
N_TRIALS="${N_TRIALS:-}"

prompt_eval_options

if [[ "$POLICY" == "act" || "$POLICY" == "act-jax" ]]; then
  ck="$POLICY_PATH"
  if [[ -f "$ck/best_val/model.pt" || -f "$ck/best_val/model.msgpack" ]]; then
    echo "Checkpoint: $ck/best_val"
  elif [[ -f "$ck/last/model.pt" || -f "$ck/last/model.msgpack" ]]; then
    echo "Checkpoint: $ck/last"
  elif [[ -f "$ck/model.pt" || -f "$ck/model.msgpack" ]]; then
    echo "Checkpoint: $ck"
  elif [[ -f "$ck" && "$ck" == *.pt ]]; then
    echo "Checkpoint: $ck"
  elif [[ -f "$ck/model.safetensors" && -f "$ck/config.json" ]]; then
    echo "Checkpoint: $ck (LeRobot ACT)"
  elif [[ -f "$ck/pretrained_model/model.safetensors" ]]; then
    echo "Checkpoint: $ck/pretrained_model (LeRobot ACT)"
  elif [[ -f "$ck/checkpoints/last/pretrained_model/model.safetensors" ]]; then
    echo "Checkpoint: $ck/checkpoints/last/pretrained_model (LeRobot ACT)"
  else
    echo "No ACT checkpoint at $POLICY_PATH" >&2
    echo "Expected best_val/model.pt, last/model.pt, or a LeRobot pretrained_model/model.safetensors." >&2
    echo "Train first: bash scripts/10_train_act.sh" >&2
    exit 1
  fi
fi

# Residual / phase-mix defaults (same env style as hybrid).
POLICY_BASE="${POLICY_BASE:-act}"
if [[ "$POLICY" == "center-depth" || "$POLICY" == "center_depth" ]]; then
  GRASP_CONFIG="${GRASP_CONFIG:-$ROOT/config/center_depth_grasp.yaml}"
else
  GRASP_CONFIG="${GRASP_CONFIG:-$ROOT/config/hybrid_grasp.yaml}"
fi
if [[ -z "${RESIDUAL_CKPT:-}" ]]; then
  case "$POLICY" in
    residual-rl|residual_rl) RESIDUAL_CKPT="$ROOT/outputs/train/residual_rl_act" ;;
    phase-mix|phase_mix) RESIDUAL_CKPT="$ROOT/outputs/train/phase_mix_act_rgb" ;;
    *) RESIDUAL_CKPT="" ;;
  esac
fi

echo "============================================================"
echo " $POLICY EVAL — FOLLOWER + D405 (Omen publisher)"
echo " - Power ON:  FOLLOWER bus + 12V + USB"
echo " - Leader can be OFF"
echo " - Omen: omen\\run_publish.bat must be streaming"
echo "============================================================"
echo "Policy:   $POLICY  ($POLICY_PATH)"
if [[ "$POLICY" == "hybrid" || "$POLICY" == "center-depth" || "$POLICY" == "center_depth" || "$POLICY" == "residual-rl" || "$POLICY" == "residual_rl" || "$POLICY" == "phase-mix" || "$POLICY" == "phase_mix" ]]; then
  echo "Base:     $POLICY_BASE"
  echo "Grasp:    $GRASP_CONFIG"
fi
if [[ -n "${RESIDUAL_CKPT:-}" ]]; then
  echo "Residual: $RESIDUAL_CKPT"
fi
echo "Follower: $FOLLOWER_PORT ($FOLLOWER_ID)"
echo "Camera:   ${CAMERA_NAMES:-$CAMERA_NAME} backend=$CAMERA_BACKEND zmq=${ZMQ_HOST:-}:${ZMQ_PORT:-}"
echo "Control:  ${CONTROL_MODE:-act25}  (act25=less jerk; reactive=twitchy; miss-grasp → bash scripts/18_dagger.sh)"
if [[ "${EVAL_MODE}" == "protocol" && -n "${PROTOCOL:-}" ]]; then
  echo "Protocol: $PROTOCOL"
  echo "Score:    y=success  n=fail after each trial (or during the run to stop early)"
  echo "Reset:    set the scene, then Enter — still prompted per trial"
  echo "Save:     y trials → data/datasets/${DATASET_NAME}_eval (disable: --no-save-successes)"
  if [[ -n "${N_TRIALS:-}" ]]; then
    echo "Trials:   $N_TRIALS per condition (override)"
  fi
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
if [[ "$POLICY" == "hybrid" || "$POLICY" == "center-depth" || "$POLICY" == "center_depth" ]]; then
  EVAL_ARGS+=(--policy-base="${POLICY_BASE:-act}")
  EVAL_ARGS+=(--grasp-config="$GRASP_CONFIG")
fi
if [[ "$POLICY" == "residual-rl" || "$POLICY" == "residual_rl" || "$POLICY" == "phase-mix" || "$POLICY" == "phase_mix" ]]; then
  EVAL_ARGS+=(--policy-base="$POLICY_BASE")
  EVAL_ARGS+=(--grasp-config="$GRASP_CONFIG")
  if [[ -n "${RESIDUAL_CKPT:-}" ]]; then
    EVAL_ARGS+=(--residual-checkpoint="$RESIDUAL_CKPT")
  fi
fi
if [[ "${EVAL_MODE}" == "protocol" && -n "${PROTOCOL:-}" ]]; then
  EVAL_ARGS+=(--protocol="$PROTOCOL")
  if [[ -n "${N_TRIALS:-}" ]]; then
    EVAL_ARGS+=(--n-trials="$N_TRIALS")
  fi
else
  EVAL_ARGS+=(--duration="$DURATION")
fi
_eval_append_control_flags
if ((${#EXTRA_EVAL_FLAGS[@]})); then
  EVAL_ARGS+=("${EXTRA_EVAL_FLAGS[@]}")
fi
run_logged eval_act "${EVAL_ARGS[@]}"
