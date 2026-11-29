#!/usr/bin/env bash
# Convert random 30/50-episode subsets (complete episodes only, seed 0) for each dataset.
set -e
PY=~/miniconda3/envs/robopolicy/bin/python
SCRIPT=/home/guanhua/FANUC85_Control/processing/convert_fanuc_batch_to_robopolicy.py
for name in line_haptic line_nonhaptic square_haptic square_nonhaptic; do
  for N in 30 50; do
    echo "================ $name  ep$N ================"
    $PY $SCRIPT \
      /home/guanhua/$name \
      --output-root /home/guanhua/robopolicy/datasets/${name}_force_ep${N} \
      --task-slug ${name}_force_ep${N} \
      --task "fanuc $name demonstration (${N} eps)" \
      --hz 30 --time-base grid \
      --action-mode delta \
      --distance-threshold-m 0 --rotation-threshold-deg 0 \
      --downsample-stride 1 \
      --force-window 64 \
      --max-episodes ${N} --episode-selection random --episode-seed 0 \
      --config-out /tmp/gen_${name}_ep${N}.json \
      --overwrite 2>&1 | grep -vE "Loading weights|it/s\]" | tail -4
    echo "---- done $name ep$N ----"
  done
done
echo "ALL SUBSET CONVERSIONS COMPLETE"
