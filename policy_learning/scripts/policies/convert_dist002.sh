#!/usr/bin/env bash
# Full data (all complete episodes), 2mm distance resampling (angle off), 30Hz grid, delta.
set -e
PY=~/miniconda3/envs/robopolicy/bin/python
SCRIPT=/home/guanhua/FANUC85_Control/processing/convert_fanuc_batch_to_robopolicy.py
for name in line_haptic line_nonhaptic square_haptic square_nonhaptic; do
  echo "================ $name  dist002 ================"
  $PY $SCRIPT \
    /home/guanhua/$name \
    --output-root /home/guanhua/robopolicy/datasets/${name}_force_dist002 \
    --task-slug ${name}_force_dist002 \
    --task "fanuc $name demonstration (dist2mm)" \
    --hz 30 --time-base grid \
    --action-mode delta \
    --distance-threshold-m 0.002 --rotation-threshold-deg 0 \
    --downsample-stride 1 \
    --force-window 64 \
    --config-out /tmp/gen_${name}_dist002.json \
    --overwrite 2>&1 | grep -vE "Loading weights|it/s\]" | tail -4
  echo "---- done $name dist002 ----"
done
echo "ALL DIST002 CONVERSIONS COMPLETE"
