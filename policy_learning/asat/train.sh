#!/usr/bin/env bash
# Train one baseline policy of the haptic_with_shade setup.
#
#   BSPLINE_REPO=/path/to/BSplineEncoder bash asat/train.sh <rep> <seed> <gpu> [trainer args, e.g. --resume latest]
#
# rep: fm_raw (original flow matching, RoboPolicy's own trainer) | bin | beast | asat | fast | acodec2 | oat
# Config: asat/configs/haptic_with_shade/<rep>/seed<seed>.json (asat/make_configs.py). Output: runs/asat_policies/...
# Prerequisites: the dataset (tools/lamp_four_conditions_6seeds_training/prepare_data.py --group haptic_with_shade),
# the fixed training pairs (asat/build_pairs.py; pass --online to decode video online instead) and the
# representations (asat/build_fixed_reps.py, build_fast.py, build_acodec2.py, oat_train.sh + build_oat.py).
set -euo pipefail
REP=${1:?rep}; SEED=${2:?seed}; GPU=${3:?gpu}; shift 3
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PL=$(dirname "$HERE")
: "${BSPLINE_REPO:?set BSPLINE_REPO}"
CFG=$HERE/configs/haptic_with_shade/$REP/seed$SEED.json
[ -f "$CFG" ] || { echo "missing $CFG (run asat/make_configs.py)" >&2; exit 2; }
cd "$PL"
export CUDA_VISIBLE_DEVICES=$GPU PYTHONPATH="$PL/src" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export FAST_DIR=$BSPLINE_REPO/third_party/ref_code/fast OAT_DIR=$BSPLINE_REPO/third_party/ref_code/oat
export AC2_PY=$BSPLINE_REPO/third_party/envs/conda/exp-ac2/bin/python AC2_PYTHONPATH="$BSPLINE_REPO/EXP:$BSPLINE_REPO/src"
PY=$PL/.venv/bin/python
OUT=$PL/runs/asat_policies/haptic_with_shade/$REP/seed$SEED
mkdir -p "$OUT"
CMD=("$PY" asat/train_token_policy.py --rep "$REP" --config "$CFG" "$@")   # fm_raw = original FM model
echo "[asat/train.sh] $(date -u +%FT%TZ) GPU=$GPU ${CMD[*]}" | tee -a "$OUT/launch.log"
exec "${CMD[@]}" >> "$OUT/train.log" 2>&1
