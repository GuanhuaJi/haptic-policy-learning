#!/usr/bin/env bash
# Train the OAT tokenizer on the FANUC chunks with the OFFICIAL OAT recipe and training code
# (BSplineEncoder third_party/ref_code/oat, scripts/run_workspace.py --config-name=train_oattok).
#
#   BSPLINE_REPO=/path/to/BSplineEncoder OAT_GPU=0 bash asat/oat_train.sh [group]
#
# Changes from the official config (CLI overrides + one extra task config; the OAT code is untouched):
#   task/tokenizer=fanuc               FANUC chunks (action_dim 8), asat/oat/hydra_config/task/tokenizer/fanuc.yaml
#   horizon=16                         chunk length of this setup (official 32)
#   tokenizer.encoder.num_registers=32 token budget as in our ArmTrack / WriteTrack OAT baselines (official 8)
#   checkpoint/val/sample every 1000 / 100 / 1000 epochs (official 10): one epoch is only 15 steps here
#   logging.mode=disabled              never sync wandb
# Unchanged: num_epochs 5001, FSQ [8,5,5,5] (vocab 1000), enc depth 2 / dec depth 4 / emb 256, causal decoder,
# pow2 nested dropout, batch 256, lr, AdamW, EMA, bf16 autocast, seed 42.
set -euo pipefail
GROUP=${1:-haptic_with_shade}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PL=$(dirname "$HERE")
REPS=$PL/runs/asat_reps/$GROUP
RUN_DIR=$REPS/oat_run${OAT_RUN_SUFFIX-_6d}
: "${BSPLINE_REPO:?set BSPLINE_REPO}"
source "$BSPLINE_REPO/third_party/scripts/env_tok.sh" >/dev/null
export CUDA_VISIBLE_DEVICES=${OAT_GPU:-0} WANDB_MODE=disabled OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export PYTHONPATH="$HERE/oat${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$RUN_DIR"
cd "$BSPLINE_REPO/third_party/ref_code/oat"
CMD=("$TOK_PY" scripts/run_workspace.py --config-dir="$HERE/oat/hydra_config" --config-name=train_oattok
     task/tokenizer=fanuc task.tokenizer.reps_dir="$REPS"
     horizon=16 tokenizer.encoder.num_registers=32
     training.checkpoint_every=1000 training.val_every=100 training.sample_every=1000
     logging.mode=disabled logging.name=fanuc_oat_$GROUP hydra.run.dir="$RUN_DIR" "$@")
{ echo "${CMD[*]}"; echo "GPU=$CUDA_VISIBLE_DEVICES oat_git=$(git rev-parse HEAD) start=$(date -u +%FT%TZ)"; } >> "$RUN_DIR/launch_cmd.txt"
exec "${CMD[@]}"
