#!/usr/bin/env bash
set -euo pipefail

root=/mnt/data/home/ubuntu/work/robopolicy
python_bin="$root/.venv/bin/python"
dataset_root="$root/datasets/fanuc85_hexkey_mix_10hz_fw64_extcrop_selected"
sidecar="$dataset_root/fanuc85_hexkey_mix_10hz_fw64/videos_shards/external/shard_000.json"
output_root="$root/datasets/fanuc85_hexkey_external_crop_selected_episodes_10hz"
log="$root/experiment/hexkey_mix/artifacts/state20_10hz_selected_crop_100k/per_episode_export.log"

mkdir -p "$(dirname "$log")"
exec >>"$log" 2>&1
echo "[$(date -u +%FT%TZ)] waiting for 10 Hz selected-crop dataset"
while [[ ! -f "$sidecar" ]] || [[ "$(jq -r '.source_crop_xywh // empty | length' "$sidecar" 2>/dev/null || true)" != "4" ]]; do
  sleep 5
done

if [[ -f "$output_root/manifest.json" ]]; then
  echo "[$(date -u +%FT%TZ)] per-episode export already complete"
  exit 0
fi

echo "[$(date -u +%FT%TZ)] per-episode export start"
PYTHONPATH="$root" "$python_bin" "$root/preprocessing/export_external_crop_per_episode.py" \
  --dataset-root "$dataset_root" \
  --task-slug fanuc85_hexkey_mix_10hz_fw64 \
  --output-root "$output_root"
echo "[$(date -u +%FT%TZ)] per-episode export complete"
