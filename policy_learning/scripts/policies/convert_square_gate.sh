#!/usr/bin/env bash
# square (haptic+nonhaptic) x {20,40,60,80,all}; force-gated resampling:
#   |F|>=1.5N kept (firm drawing, force preserved); |F|<1.5N distance/rot resampled (2mm/10deg).
# delta, uniform 30Hz base, vision+force(64).
set -e
PY=~/miniconda3/envs/robopolicy/bin/python
SCRIPT=/home/guanhua/FANUC85_Control/processing/convert_fanuc_batch_to_robopolicy.py
DS=/home/guanhua/robopolicy/datasets
common=(--hz 30 --time-base grid --action-mode delta
        --force-gate-threshold 1.5 --distance-threshold-m 0.002 --rotation-threshold-deg 10
        --downsample-stride 1 --force-window 64 --overwrite)
for task in square_haptic square_nonhaptic; do
  for N in 20 40 60 80; do
    echo "================ $task gate ep$N ================"
    $PY $SCRIPT /home/guanhua/draw_data/$task \
      --output-root $DS/draw_${task}_gate_ep${N} --task-slug draw_${task}_gate_ep${N} \
      --task "draw $task (gate1.5 dist2 rot10)" \
      --max-episodes $N --episode-selection random --episode-seed 0 \
      --config-out /tmp/draw_${task}_gate_ep${N}.json "${common[@]}" \
      2>&1 | grep -E "total_samples" | tail -1
    echo "---- done $task gate ep$N ----"
  done
  echo "================ $task gate all ================"
  $PY $SCRIPT /home/guanhua/draw_data/$task \
    --output-root $DS/draw_${task}_gate_all --task-slug draw_${task}_gate_all \
    --task "draw $task (gate1.5 dist2 rot10)" \
    --config-out /tmp/draw_${task}_gate_all.json "${common[@]}" \
    2>&1 | grep -E "total_samples" | tail -1
  echo "---- done $task gate all ----"
done
echo "ALL SQUARE-GATE CONVERSIONS COMPLETE"
