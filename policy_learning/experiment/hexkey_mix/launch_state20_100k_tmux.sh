#!/usr/bin/env bash
set -euo pipefail

root=/mnt/data/home/ubuntu/work/robopolicy
config_dir="$root/experiment/hexkey_mix/state20_configs"
artifact_dir="$root/experiment/hexkey_mix/artifacts/state20_100k"
log_dir="$artifact_dir/logs"
trainer="$root/scripts/policies/test_robot_flow_trainer_v2.py"
python_bin="$root/.venv/bin/python"

mkdir -p "$log_dir"

scales=(p1k p10k p100k)
for gpu in 0 1 2; do
  scale=${scales[$gpu]}
  session="hexkey_state20_${scale}"
  lstm="hexkey_mix_A_10hz_chunk16_state20_lstm_${scale}_seed0"
  mlp="hexkey_mix_A_10hz_chunk16_state20_mlp_${scale}_seed0"

  if tmux has-session -t "$session" 2>/dev/null; then
    echo "session already exists: $session" >&2
    exit 1
  fi

  command=$(printf \
    'cd %q && export PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=%q PYTHONPATH=src && %q %q --config %q >%q 2>&1 && %q %q --config %q >%q 2>&1' \
    "$root" "$gpu" "$python_bin" "$trainer" "$config_dir/$lstm.json" "$log_dir/$lstm.log" \
    "$python_bin" "$trainer" "$config_dir/$mlp.json" "$log_dir/$mlp.log")

  tmux new-session -d -s "$session" "$command"
  echo "started $session on GPU $gpu: $lstm -> $mlp"
done
