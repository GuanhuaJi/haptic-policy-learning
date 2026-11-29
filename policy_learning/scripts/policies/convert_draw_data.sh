#!/usr/bin/env bash
# draw_data -> 4 tasks x {20,40,60,80,all} episodes; delta, uniform 30Hz, no resampling, vision+force.
set -e
PY=~/miniconda3/envs/robopolicy/bin/python
SCRIPT=/home/guanhua/FANUC85_Control/processing/convert_fanuc_batch_to_robopolicy.py
DS=/home/guanhua/robopolicy/datasets
common=(--hz 30 --time-base grid --action-mode delta
        --distance-threshold-m 0 --rotation-threshold-deg 0 --downsample-stride 1
        --force-window 64 --overwrite)
for task in line_haptic line_nonhaptic square_haptic square_nonhaptic; do
  for N in 20 40 60 80; do
    echo "================ $task ep$N ================"
    $PY $SCRIPT /home/guanhua/draw_data/$task \
      --output-root $DS/draw_${task}_ep${N} --task-slug draw_${task}_ep${N} \
      --task "draw $task" \
      --max-episodes $N --episode-selection random --episode-seed 0 \
      --config-out /tmp/draw_${task}_ep${N}.json "${common[@]}" \
      2>&1 | grep -vE "Loading weights|it/s\]" | tail -3
    echo "---- done $task ep$N ----"
  done
  echo "================ $task all ================"
  $PY $SCRIPT /home/guanhua/draw_data/$task \
    --output-root $DS/draw_${task}_all --task-slug draw_${task}_all \
    --task "draw $task" \
    --config-out /tmp/draw_${task}_all.json "${common[@]}" \
    2>&1 | grep -vE "Loading weights|it/s\]" | tail -3
  echo "---- done $task all ----"
done
echo "ALL DRAW_DATA CONVERSIONS COMPLETE"
