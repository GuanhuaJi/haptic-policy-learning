#!/usr/bin/env bash
set -euo pipefail

ROOT="/mnt/data/home/ubuntu/work/robopolicy"
CONFIG_DIR="$ROOT/experiment/hexkey_single/v2_state_aux_20260808_configs"
LOG_DIR="$ROOT/experiment/hexkey_single/artifacts/v2_state_aux_20260808_training/logs"
PYTHON="$ROOT/.venv/bin/python"
TRAINER="$ROOT/scripts/policies/test_robot_flow_trainer_v2.py"

mkdir -p "$LOG_DIR"

launch() {
  local session="$1"
  local gpu="$2"
  local config_name="$3"
  local config="$CONFIG_DIR/$config_name.json"
  local log="$LOG_DIR/$config_name.log"

  if tmux has-session -t "$session" 2>/dev/null; then
    echo "Session already exists: $session" >&2
    return 1
  fi
  tmux new-session -d -s "$session" \
    "cd '$ROOT' && export PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES='$gpu' PYTHONPATH=src && '$PYTHON' '$TRAINER' --config '$config' >'$log' 2>&1"
  echo "$session gpu=$gpu log=$log"
}

launch hksv2_aux_A 0 hexkey_single_v2_A_10hz_chunk16_state20_lstm_h24_baseline_seed0
launch hksv2_aux_B 1 hexkey_single_v2_B_10hz_chunk16_state20_lstm_h24_relative_traj_seed0
launch hksv2_aux_C 2 hexkey_single_v2_C_10hz_chunk16_state20_lstm_h24_relative_traj_alias_seed0
launch hksv2_aux_D 3 hexkey_single_v2_D_10hz_chunk16_state20_lstm_h32_relative_traj_alias_moddrop_seed0
