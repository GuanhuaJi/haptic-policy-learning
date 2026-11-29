#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONDA_BIN="${CONDA_BIN:-conda}"
ENV_NAME="${ENV_NAME:-robopolicy}"
CONFIG="${1:-src/policies/config/fanuc_haptic_1s.json}"

cd "${SCRIPT_DIR}"
"${CONDA_BIN}" run --no-capture-output -n "${ENV_NAME}" python scripts/policies/test_robot_flow_trainer_v2.py \
  --config "${CONFIG}"
