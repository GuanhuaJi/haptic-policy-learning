#!/usr/bin/env bash
set -euo pipefail

CONDA_BIN="${CONDA_BIN:-conda}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

extra_args=()
if [[ "${LOCK_GRIPPER_YAW:-0}" == "1" ]]; then
  extra_args+=(--lock-gripper-yaw --locked-yaw "${LOCKED_YAW:-0}")
fi

cd "$SCRIPT_DIR"
exec "$CONDA_BIN" run --no-capture-output -n fanuc-realsense python -u \
  "$SCRIPT_DIR/3-admittance_controller_consolidate.py" "${extra_args[@]}" "$@"
