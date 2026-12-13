#!/usr/bin/env bash
# Collect teleop episodes into data/datasets/<name>/ (Mac). Omen publisher must be running.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=scripts/_common.sh
source "$ROOT/scripts/_common.sh"
require_conda_lerobot
load_ports
require_follower_port_exists
require_leader_port_exists
load_camera

DATASET_NAME="${DATASET_NAME:-so101_bag_clip_bowl}"
NUM_EPISODES="${NUM_EPISODES:-100}"
TASK="${TASK:-Place bag clip in bowl}"
CONDITION="${CONDITION:-}"

EXISTING="$(dataset_episode_count)"
banner_both_arms
echo "Follower: $FOLLOWER_PORT ($FOLLOWER_ID)  PID P=$FOLLOWER_P I=$FOLLOWER_I D=$FOLLOWER_D"
echo "Leader:   $LEADER_PORT ($LEADER_ID)"
echo "Camera:   ${CAMERA_NAMES:-$CAMERA_NAME} backend=$CAMERA_BACKEND zmq=${ZMQ_HOST:-}:${ZMQ_PORT:-}"
echo "Dataset:  $(dataset_local_root)  existing=$EXISTING  target=$NUM_EPISODES"
echo "Task:     $TASK"
if [[ -n "$CONDITION" ]]; then
  echo "Condition: $CONDITION  (stamped on each saved episode)"
fi
echo "Script:   home → jaw OPEN → grasp → place → RELEASE → save immediately (20–35s)"
echo "Depth:    wrist millimetres; gripper tips should read ~140–150 mm (14–15 cm from the camera)"
echo "IK:       learned joints and tip pose are saved with each episode when outputs/ik_learner.npz exists"
echo "Episode:  n = save, r = redo, q = quit  — keep this terminal focused"
echo "Docs:     docs/data_quality.md"
if [[ "$NUM_EPISODES" -lt 50 ]]; then
  echo "Note: SO-101 scaling study — ACT jumps sharply toward ~100 clean demos."
fi
confirm_continue

export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
RECORD_ARGS=(
  --dataset="$DATASET_NAME"
  --num-episodes="$NUM_EPISODES"
  --task="$TASK"
  --yes
)
if [[ -n "$CONDITION" ]]; then
  RECORD_ARGS+=(--condition="$CONDITION")
fi
run_logged record "$(conda_lerobot_python)" -m so101 record "${RECORD_ARGS[@]}"
