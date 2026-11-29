#!/usr/bin/env bash
set -euo pipefail

root=/mnt/data/home/ubuntu/work/robopolicy
config_dir="$root/experiment/hexkey_mix/state60_30hz_lstm_configs"
artifact_dir="$root/experiment/hexkey_mix/artifacts/state60_30hz_100k"
log_dir="$artifact_dir/logs"
trainer="$root/scripts/policies/test_robot_flow_trainer_v2.py"
python_bin="$root/.venv/bin/python"

mkdir -p "$log_dir"

scales=(p1k p10k)
for gpu in 0 1; do
  scale=${scales[$gpu]}
  session="hexkey_state60_30hz_${scale}"
  name="hexkey_mix_B_30hz_chunk48_state60_lstm_${scale}_seed0"

  if tmux has-session -t "$session" 2>/dev/null; then
    echo "session already exists: $session" >&2
    exit 1
  fi

  command=$(printf \
    'cd %q && export PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=%q PYTHONPATH=src && %q %q --config %q >%q 2>&1' \
    "$root" "$gpu" "$python_bin" "$trainer" "$config_dir/$name.json" "$log_dir/$name.log")

  tmux new-session -d -s "$session" "$command"
  echo "started $session on GPU $gpu: $name"
done
