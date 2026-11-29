#!/usr/bin/env bash
# Train using a user-selected policy environment and explicit configuration.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ $# -lt 1 ]]; then
  echo "Usage: $0 CONFIG_JSON [trainer arguments...]" >&2
  exit 2
fi
CONFIG_PATH="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
shift
[[ -f "$CONFIG_PATH" ]] || { echo "Missing config: $CONFIG_PATH" >&2; exit 2; }
export PYTHONPATH="$ROOT/policy_learning/src${PYTHONPATH:+:$PYTHONPATH}"
cd "$ROOT/policy_learning"
exec "${PYTHON:-python}" scripts/policies/test_robot_flow_trainer_v2.py --config "$CONFIG_PATH" "$@"
