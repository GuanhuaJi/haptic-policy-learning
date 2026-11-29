#!/usr/bin/env bash
set -euo pipefail

root=/mnt/data/home/ubuntu/work/robopolicy
python_bin="$root/.venv/bin/python"
rebuilder="$root/preprocessing/rebuild_external_crop_dataset.py"
trainer="$root/scripts/policies/test_robot_flow_trainer_v2.py"
slug=fanuc85_hexkey_mix_30hz_fw64_extcrop320
dataset_dir="$root/datasets/$slug"
source_dataset="$root/datasets/fanuc85_hexkey_mix_30hz_fw64"
config_dir="$root/experiment/hexkey_mix/state60_30hz_extcrop320_lstm_configs"
artifact_dir="$root/experiment/hexkey_mix/artifacts/state60_30hz_extcrop320_100k"
log_dir="$artifact_dir/logs"
queue_log="$artifact_dir/queue.log"

mkdir -p "$log_dir"
exec >>"$queue_log" 2>&1

if [[ -e "$dataset_dir" ]]; then
  echo "[$(date -u +%FT%TZ)] abort: conversion target already exists: $slug"
  exit 1
fi

echo "[$(date -u +%FT%TZ)] conversion start: external ROI=(160,160,320,320)"
"$python_bin" "$rebuilder" \
  --source-root "$source_dataset" \
  --output-root "$dataset_dir" \
  --task-slug fanuc85_hexkey_mix_30hz_fw64 \
  --image-size 256 \
  --crop-xywh 160 160 320 320
echo "[$(date -u +%FT%TZ)] conversion complete"

pids=()
scales=(p1k p10k)
for offset in 0 1; do
  gpu=$((offset + 2))
  scale=${scales[$offset]}
  name="hexkey_mix_B_30hz_chunk48_state60_lstm_${scale}_seed0_extcrop320"
  echo "[$(date -u +%FT%TZ)] training start: $name gpu=$gpu"
  CUDA_VISIBLE_DEVICES="$gpu" PYTHONUNBUFFERED=1 PYTHONPATH=src \
    "$python_bin" "$trainer" --config "$config_dir/$name.json" \
    >"$log_dir/$name.log" 2>&1 &
  pids+=("$!")
done

failed=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    failed=1
  fi
done
echo "[$(date -u +%FT%TZ)] training jobs exited: failed=$failed"
exit "$failed"
