#!/usr/bin/env bash
# Launch every haptic_with_shade baseline (7 reps x the given seeds) round-robin over the given GPUs, all at once.
#   BSPLINE_REPO=/path/to/BSplineEncoder bash asat/launch_all.sh 0,1,2,3 [seeds, default 0]
# PIDs -> runs/asat_policies/haptic_with_shade/pids.txt (rep seed gpu pid). Logs: <out_dir>/train.log.
set -euo pipefail
GPUS=(${1//,/ })
SEEDS=${2:-0}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PL=$(dirname "$HERE")
: "${BSPLINE_REPO:?set BSPLINE_REPO}"
export HF_HOME=${HF_HOME:-/scratch/wangpc/.cache/huggingface}
PIDS=$PL/runs/asat_policies/haptic_with_shade/pids.txt
mkdir -p "$(dirname "$PIDS")"
i=0
for SEED in ${SEEDS//,/ }; do
  for REP in asat fm_raw bin beast fast acodec2 oat; do
    GPU=${GPUS[$((i % ${#GPUS[@]}))]}
    nohup bash "$HERE/train.sh" "$REP" "$SEED" "$GPU" > /dev/null 2>&1 &
    echo "$REP $SEED $GPU $! $(date -u +%FT%TZ)" | tee -a "$PIDS"
    i=$((i + 1))
    sleep 5
  done
done
