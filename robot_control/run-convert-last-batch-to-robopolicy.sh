#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONDA_BIN="${CONDA_BIN:-conda}"
ENV_NAME="${ENV_NAME:-fanuc-realsense}"
BATCH_DIR="${1:-}"
# Any args after the batch dir are forwarded verbatim to the converter, e.g.
#   run-convert-last-batch-to-robopolicy.sh <batch> --force-constant-yaw 0
EXTRA_ARGS=("${@:2}")

if [[ -z "${BATCH_DIR}" ]]; then
  BATCH_DIR="$(find "${SCRIPT_DIR}/dataset" -maxdepth 1 -type d -name 'batch_*' | sort | tail -1)"
fi

if [[ -z "${BATCH_DIR}" ]]; then
  echo "No batch_* directory found under ${SCRIPT_DIR}/dataset" >&2
  exit 1
fi

"${CONDA_BIN}" run -n "${ENV_NAME}" python "${SCRIPT_DIR}/processing/convert_fanuc_batch_to_robopolicy.py" \
  "${BATCH_DIR}" \
  --overwrite \
  "${EXTRA_ARGS[@]}"

"${CONDA_BIN}" run -n "${ENV_NAME}" python "${SCRIPT_DIR}/processing/validate_robopolicy_dataset.py" \
  /home/msc/Desktop/robopolicy/data/fanuc_haptic
