#!/usr/bin/env bash
# Capture episode start/end pose (config/home_qpos.yaml + protocols + rest).
# Rest only: bash scripts/capture_home.sh --rest
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=scripts/_common.sh
source "$ROOT/scripts/_common.sh"
require_conda_lerobot
load_ports
require_follower_port_exists
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
so101_python capture-home "$@"
