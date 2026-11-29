#!/usr/bin/env sh
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)

exec python3 "$SCRIPT_DIR/1-receiver-from-rtos/1-receiver-from-rtos.py" \
  --local-ip "192.168.1.201" \
  --local-port "57831" \
  --server-ip "192.168.1.100" \
  --server-port "3829" \
  --host-pc-ip "192.168.1.20" \
  --host-pc-port "57500" \
  --target-value-count "30"