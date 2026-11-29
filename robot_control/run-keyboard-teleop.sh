#!/usr/bin/env bash
set -euo pipefail

CONDA_BIN="${CONDA_BIN:-conda}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

cd "$SCRIPT_DIR"
exec "$CONDA_BIN" run --no-capture-output -n fanuc-realsense python -u \
  "$SCRIPT_DIR/deploy/keyboard_teleop_latency.py" "$@"
