#!/usr/bin/env bash
set -euo pipefail

root=/mnt/data/home/ubuntu/work/robopolicy
run_root="$root/experiment/hexkey_mix/artifacts/runs_hexkey_mix_state20"
stage="$root/experiment/hexkey_mix/state20_release/assets"
log="$root/experiment/hexkey_mix/artifacts/state20_100k/upload.log"
repo=YixiaoWang7/robopolicy
tag=fanuc85-hexkey-mix-state20-2026-08-07

mkdir -p "$stage" "$(dirname "$log")"
exec >>"$log" 2>&1

for encoder in lstm mlp; do
  for scale in p1k p10k p100k; do
    name="hexkey_mix_A_10hz_chunk16_state20_${encoder}_${scale}_seed0"
    run="$run_root/$name"
    final="$run/checkpoints/ckpt_final.pt"
    curve="$run/loss_curves.png"
    config="$run/run_config.resolved.json"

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
  done
done
