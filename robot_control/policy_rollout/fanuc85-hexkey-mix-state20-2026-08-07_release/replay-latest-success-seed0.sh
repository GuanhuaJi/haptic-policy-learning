#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT=/home/msc/Desktop/FANUC85_Control
RECORD_ROOT="$REPO_ROOT/policy_rollout/fanuc85-hexkey-mix-state20-2026-08-07_release/hexkey_v3_good_recover_A_10hz_chunk16_state20_lstm_p10k_seed0_ckpt_final/deploy_recordings"
ANCHOR="$REPO_ROOT/dataset/batch_20260810-194010/anchor.json"

latest_success="$(find "$RECORD_ROOT" -mindepth 1 -maxdepth 1 -type d -name 'success_*' -printf '%T@\t%p\n' | sort -nr | head -n 1 | cut -f2-)"
if [[ -z "$latest_success" ]]; then
  echo "No success_* rollout found under $RECORD_ROOT" >&2
  exit 1
fi

echo "Latest successful rollout: $latest_success"
exec "$REPO_ROOT/run-replay-episode.sh" "$latest_success" --anchor "$ANCHOR" --compare-video "$@"
