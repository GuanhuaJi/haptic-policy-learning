#!/usr/bin/env bash
# Convert Ubuntu batches and generate a matching policy configuration.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ $# -lt 1 ]]; then
  echo "Usage: $0 BATCH_DIR [converter arguments...]" >&2
  exit 2
fi
OUTPUT_ROOT="${OUTPUT_ROOT:-$ROOT/policy_learning/data/fanuc_haptic}"
CONFIG_OUT="${CONFIG_OUT:-$ROOT/configs/generated/fanuc_haptic.json}"
# Keep output selection unambiguous so validation checks the actual output.
for arg in "$@"; do
  case "$arg" in
    --output-root|--output-root=*|--config-out|--config-out=*)
      echo "Set OUTPUT_ROOT and CONFIG_OUT environment variables instead." >&2
      exit 2 ;;
  esac
done
mkdir -p "$(dirname "$CONFIG_OUT")"
"${PYTHON:-python}" "$ROOT/robot_control/processing/convert_fanuc_batch_to_robopolicy.py" \
  "$@" --output-root "$OUTPUT_ROOT" --config-out "$CONFIG_OUT"
"${PYTHON:-python}" "$ROOT/robot_control/processing/validate_robopolicy_dataset.py" "$OUTPUT_ROOT"
