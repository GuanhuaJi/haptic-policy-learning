#!/usr/bin/env bash
set -euo pipefail

CONDA_BIN="${CONDA_BIN:-conda}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROBO_ROOT="${ROBO_ROOT:-$(cd "$SCRIPT_DIR/../policy_learning" && pwd)}"
CHECKPOINT="${CHECKPOINT:-$ROBO_ROOT/runs/fanuc_haptic/checkpoints/ckpt_step_0002000.pt}"
CONFIG="${CONFIG:-$ROBO_ROOT/src/policies/config/fanuc_haptic_1s.json}"
POLICY_HOST="${POLICY_HOST:-127.0.0.1}"
POLICY_PORT="${POLICY_PORT:-9555}"
read -r N_OBS_STEPS N_IMAGE_OBS_STEPS < <(
python3 - "$CONFIG" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
try:
    payload = json.loads(path.read_text(encoding="utf-8"))
except Exception:
    print(1, 1)
    raise SystemExit(0)

steps = 1
state_steps = None
image_steps = 1
for feature in payload.get("feature", {}).get("features", []):
    try:
        feature_steps = max(1, int(feature.get("history", 0)) + 1)
        steps = max(steps, feature_steps)
        if feature.get("key") == "state":
            state_steps = feature_steps
        if feature.get("key") == "images":
            image_steps = feature_steps
    except Exception:
        pass
print(state_steps if state_steps is not None else steps, image_steps)
PY
)
CHECKPOINT_DIR="$(cd "$(dirname "$CHECKPOINT")" && pwd)"
CHECKPOINT_FILENAME="$(basename "$CHECKPOINT")"
CHECKPOINT_STEM="${CHECKPOINT_FILENAME%.pt}"
# Keep recordings from every exact checkpoint in a separate directory.  Using
# the full checkpoint stem also distinguishes final and interim training steps.
DEFAULT_RECORD_ROOT="$CHECKPOINT_DIR/$CHECKPOINT_STEM/deploy_recordings"
POLICY_RECORD_ROOT="${POLICY_RECORD_ROOT:-$DEFAULT_RECORD_ROOT}"

cleanup() {
  if [[ -n "${SERVER_PID:-}" ]]; then
    python3 - "$POLICY_HOST" "$POLICY_PORT" <<'PY' 2>/dev/null || true
import pickle
import socket
import struct
import sys

host = sys.argv[1]
port = int(sys.argv[2])
payload = pickle.dumps({"type": "quit"}, protocol=pickle.HIGHEST_PROTOCOL)
with socket.create_connection((host, port), timeout=1.0) as conn:
    conn.sendall(struct.pack("<Q", len(payload)) + payload)
PY
  fi
  if [[ -n "${SERVER_PID:-}" ]]; then
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM HUP

cd "$ROBO_ROOT"
"$CONDA_BIN" run --no-capture-output -n robopolicy python -u \
  "$ROBO_ROOT/scripts/policies/fanuc_policy_server.py" \
  --checkpoint "$CHECKPOINT" \
  --config "$CONFIG" \
  --host "$POLICY_HOST" \
  --port "$POLICY_PORT" &
SERVER_PID=$!

for _ in $(seq 1 120); do
  if bash -c ":</dev/tcp/$POLICY_HOST/$POLICY_PORT" 2>/dev/null; then
    break
  fi
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "Policy server exited before opening $POLICY_HOST:$POLICY_PORT" >&2
    exit 1
  fi
  sleep 1
done

cd "$SCRIPT_DIR"
"$CONDA_BIN" run --no-capture-output -n fanuc-realsense python -u \
  "$SCRIPT_DIR/deploy/policy_client.py" \
  --policy-host "$POLICY_HOST" \
  --policy-port "$POLICY_PORT" \
  --n-obs-steps "$N_OBS_STEPS" \
  --n-image-obs-steps "$N_IMAGE_OBS_STEPS" \
  --record-root "$POLICY_RECORD_ROOT" \
  "$@"
