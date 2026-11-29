#!/usr/bin/env bash
set -euo pipefail

CONDA_BIN="${CONDA_BIN:-conda}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# --no-capture-output so the live fps / stall lines stream to the terminal
# (plain `conda run` buffers them and you see nothing until it exits).
cd "$SCRIPT_DIR"
exec "$CONDA_BIN" run --no-capture-output -n fanuc-realsense python -u \
  "$SCRIPT_DIR/minimal_camera_test.py" "$@"
