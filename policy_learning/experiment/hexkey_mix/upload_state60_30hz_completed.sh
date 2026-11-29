#!/usr/bin/env bash
set -euo pipefail

root=/mnt/data/home/ubuntu/work/robopolicy
tag=fanuc85-hexkey-mix-state20-2026-08-07
repo=YixiaoWang7/robopolicy
baseline_root="$root/experiment/hexkey_mix/artifacts/runs_hexkey_mix_state60_30hz"
crop_root="$root/experiment/hexkey_mix/artifacts/runs_hexkey_mix_state60_30hz_extcrop_selected"
stage="$root/experiment/hexkey_mix/state20_release/assets"
artifact_dir="$root/experiment/hexkey_mix/artifacts/state60_30hz_release_upload"
log="$artifact_dir/upload.log"
release_notes="$root/experiment/hexkey_mix/state20_release/README.md"

mkdir -p "$stage" "$artifact_dir"
exec >>"$log" 2>&1

upload_run() {
  local run_root=$1
  local name=$2
  local final="$run_root/$name/checkpoints/ckpt_final.pt"
  local curve="$run_root/$name/loss_curves.png"
  local config="$run_root/$name/run_config.resolved.json"

  while [[ ! -f "$final" || ! -f "$curve" || ! -f "$config" ]]; do
    sleep 30
  done

  ln -f "$final" "$stage/${name}_ckpt_final.pt"
  ln -f "$curve" "$stage/${name}_loss_curves.png"
  ln -f "$config" "$stage/${name}.json"

  echo "[$(date -u +%FT%TZ)] upload start: $name"
  gh release upload "$tag" \
    "$stage/${name}.json" \
    "$stage/${name}_ckpt_final.pt" \
    "$stage/${name}_loss_curves.png" \
    --repo "$repo" --clobber
  echo "[$(date -u +%FT%TZ)] upload complete: $name"
}

for scale in p1k p10k; do
  upload_run \
    "$baseline_root" \
    "hexkey_mix_B_30hz_chunk48_state60_lstm_${scale}_seed0"
done

for scale in p1k p10k; do
  upload_run \
    "$crop_root" \
    "hexkey_mix_B_30hz_chunk48_state60_lstm_${scale}_seed0_extcrop_selected"
done

completed_notes="$artifact_dir/README.completed.md"
sed \
  -e 's/with placeholders for four 60-frame/plus four completed 60-frame/' \
  -e 's/60-frame, 30 Hz LSTM extension (training)/60-frame, 30 Hz LSTM extension (complete)/' \
  -e 's/Placeholder runs and planned assets/Runs and assets (complete)/' \
  -e 's/| training |/| complete |/g' \
  -e 's/Each placeholder receives/Each row has/' \
  "$release_notes" >"$completed_notes"

cp "$completed_notes" "$stage/README.md"
gh release edit "$tag" --repo "$repo" --notes-file "$completed_notes"
gh release upload "$tag" "$stage/README.md" --repo "$repo" --clobber
echo "[$(date -u +%FT%TZ)] release notes marked complete"
