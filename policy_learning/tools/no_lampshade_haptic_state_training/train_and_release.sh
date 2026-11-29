#!/usr/bin/env bash
# Execute only on the training machine, from the repository root.
set -euo pipefail
handoff=tools/no_lampshade_haptic_state_training
run_root=runs/no_lampshade_haptic_state20
[[ -f "$handoff/experiment.json" ]] || { echo 'Run from repository root.' >&2; exit 1; }
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
parallel=${PARALLEL_SEEDS:-3}
[[ "$parallel" == 1 || "$parallel" == 3 ]] || { echo 'PARALLEL_SEEDS must be 1 or 3.' >&2; exit 1; }
mkdir -p "$run_root"
exec 9>"$run_root/scheduler.lock"
flock -n 9 || { echo 'Another scheduler is already running.' >&2; exit 1; }
[[ -z $(git diff --name-only HEAD) ]] || { echo 'Commit or isolate tracked changes before training.' >&2; exit 1; }
commit=$(git rev-parse HEAD)
if [[ -f "$run_root/training_commit.txt" ]]; then
  [[ $(cat "$run_root/training_commit.txt") == "$commit" ]] || {
    echo 'Training commit changed; use the original code/configs to resume.' >&2; exit 1;
  }
else
  printf '%s\n' "$commit" > "$run_root/training_commit.txt"
fi
pids=()
failed=0
for seed in 0 1 2; do
  out="$run_root/seed$seed"
  mkdir -p "$out"
  if [[ -f "$out/checkpoints/ckpt_final.pt" ]]; then
    python "$handoff/publish_results.py" --seed "$seed" --check-only
    continue
  fi
  resume=()
  if compgen -G "$out/checkpoints/ckpt_step_*.pt" > /dev/null; then resume=(--resume latest); fi
  python -u scripts/policies/test_robot_flow_trainer_v2.py \
    --config "$handoff/seed$seed.json" "${resume[@]}" >> "$out/train.log" 2>&1 &
  pid=$!
  printf '%s\n' "$pid" > "$out/train.pid"
  if [[ "$parallel" == 1 ]]; then
    wait "$pid" || failed=1
  else
    pids+=("$pid")
  fi
done
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
[[ "$failed" == 0 ]] || { echo 'A seed failed; inspect train.log and resume.' >&2; exit 1; }
python "$handoff/publish_results.py" 2>&1 | tee -a "$run_root/publish.log"
