#!/usr/bin/env bash
# Use the sibling policy module; require an explicit checkpoint/config pair.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
: "${CHECKPOINT:?Set CHECKPOINT to the checkpoint file}"
: "${CONFIG:?Set CONFIG to its matching JSON configuration}"
[[ -f "$CHECKPOINT" && -f "$CONFIG" ]] || { echo "Checkpoint or configuration missing" >&2; exit 2; }
export CHECKPOINT="$(cd "$(dirname "$CHECKPOINT")" && pwd)/$(basename "$CHECKPOINT")"
export CONFIG="$(cd "$(dirname "$CONFIG")" && pwd)/$(basename "$CONFIG")"
export ROBO_ROOT="$ROOT/policy_learning"
export PYTHONPATH="$ROBO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
exec bash "$ROOT/robot_control/run-policy-client.sh" "$@"
