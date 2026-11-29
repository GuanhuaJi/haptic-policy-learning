#!/usr/bin/env bash
set -euo pipefail

root=/mnt/data/home/ubuntu/work/robopolicy
tag=fanuc85-hexkey-mix-state20-2026-08-07
repo=YixiaoWang7/robopolicy
run_root="$root/experiment/hexkey_mix/artifacts/runs_hexkey_mix_state20_10hz_extcrop_selected"
stage="$root/experiment/hexkey_mix/state20_release/assets"
artifact_dir="$root/experiment/hexkey_mix/artifacts/state20_10hz_selected_crop_release_upload"
log="$artifact_dir/upload.log"
release_notes="$root/experiment/hexkey_mix/state20_release/README.md"

mkdir -p "$stage" "$artifact_dir"
exec >>"$log" 2>&1

upload_run() {
  local name=$1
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
  upload_run "hexkey_mix_A_10hz_chunk16_state20_lstm_${scale}_seed0_extcrop_selected"
done

completed_notes="$artifact_dir/README.completed.md"
sed \
  -e 's/User-selected external crop comparison (training)/User-selected external crop comparison (complete)/' \
  -e 's/Placeholder crop runs and four-run comparison/Four-run comparison (complete)/' \
  -e 's/| training |/| complete |/g' \
  "$release_notes" >"$completed_notes"

cp "$completed_notes" "$stage/README.md"
gh release edit "$tag" --repo "$repo" --notes-file "$completed_notes"
gh release upload "$tag" "$stage/README.md" --repo "$repo" --clobber
echo "[$(date -u +%FT%TZ)] release notes marked complete"
