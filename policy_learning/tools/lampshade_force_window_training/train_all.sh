#!/usr/bin/env bash
set -euo pipefail
# Run from repository root after prepare_data.py. Select a free GPU externally.
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
handoff=tools/lampshade_force_window_training
run_root=runs/lampshade_force_window
mkdir -p "$run_root"
current_commit=$(git rev-parse HEAD)
if [[ -f "$run_root/training_commit.txt" ]]; then
  [[ $(cat "$run_root/training_commit.txt") == "$current_commit" ]] || {
    echo 'Training commit changed; inspect the existing runs before resuming.' >&2
    exit 1
  }
else
  printf '%s\n' "$current_commit" > "$run_root/training_commit.txt"
fi
for group in haptic_fw64_nostate_delta haptic_fw256_nostate_delta haptic_fw64_state_absolute nonhaptic_fw256_nostate_delta; do
  for seed in 0 1 2; do
    output="$run_root/$group/seed$seed"
    mkdir -p "$output"
    resume=()
    if [[ -f "$output/checkpoints/ckpt_final.pt" ]]; then
      resume=(--resume "$output/checkpoints/ckpt_final.pt")
    elif compgen -G "$output/checkpoints/ckpt_step_*.pt" > /dev/null; then
      resume=(--resume latest)
    fi
    python -u scripts/policies/test_robot_flow_trainer_v2.py \
      --config "$handoff/configs/$group/seed$seed.json" "${resume[@]}" \
      2>&1 | tee -a "$output/train.log"
  done
done
# Upload automatically only after all twelve runs finish and pass validation.
python "$handoff/publish_results.py"
