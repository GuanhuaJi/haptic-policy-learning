#!/usr/bin/env bash
set -euo pipefail

root=/mnt/data/home/ubuntu/work/robopolicy
python_bin="$root/.venv/bin/python"
selection="$root/experiment/hexkey_mix/external_crop_selection.json"
artifact_dir="$root/experiment/hexkey_mix/artifacts/state60_30hz_selected_crop_100k"
locked_selection="$artifact_dir/selection.locked.json"
queue_log="$artifact_dir/queue.log"
source_dataset="$root/datasets/fanuc85_hexkey_mix_30hz_fw64"
dataset_dir="$root/datasets/fanuc85_hexkey_mix_30hz_fw64_extcrop_selected"
rebuilder="$root/preprocessing/rebuild_external_crop_dataset.py"
generator="$root/experiment/hexkey_mix/make_state60_30hz_selected_crop_lstm_configs.py"
config_dir="$root/experiment/hexkey_mix/state60_30hz_selected_crop_lstm_configs"
trainer="$root/scripts/policies/test_robot_flow_trainer_v2.py"
log_dir="$artifact_dir/logs"

mkdir -p "$log_dir"
exec >>"$queue_log" 2>&1
echo "[$(date -u +%FT%TZ)] waiting for Web UI selection: $selection"
while [[ ! -f "$selection" ]]; do
  sleep 5
done

cp "$selection" "$locked_selection"
read -r x y width height < <(jq -r '.crop_xywh | @tsv' "$locked_selection")
if (( width != height || width <= 224 || x < 0 || y < 0 )); then
  echo "invalid crop_xywh: $x $y $width $height"
  exit 1
fi
echo "[$(date -u +%FT%TZ)] selection locked: ($x,$y,$width,$height)"

if [[ -e "$dataset_dir" ]]; then
  echo "[$(date -u +%FT%TZ)] abort: dataset target already exists: $dataset_dir"
  exit 1
fi

"$python_bin" "$generator" --selection "$locked_selection"
echo "[$(date -u +%FT%TZ)] dataset rebuild start"
"$python_bin" "$rebuilder" \
  --source-root "$source_dataset" \
  --output-root "$dataset_dir" \
  --task-slug fanuc85_hexkey_mix_30hz_fw64 \
  --image-size 256 \
  --crop-xywh "$x" "$y" "$width" "$height"
echo "[$(date -u +%FT%TZ)] dataset rebuild complete"

pids=()
scales=(p1k p10k)
for offset in 0 1; do
  gpu=$((offset + 2))
  scale=${scales[$offset]}
  name="hexkey_mix_B_30hz_chunk48_state60_lstm_${scale}_seed0_extcrop_selected"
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
