#!/usr/bin/env sh
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)

exec python3 "$SCRIPT_DIR/2-receiver-from-windows/2-receiver-from-windows.py" \
  --bind-ip "0.0.0.0" \
  --bind-port "9000"