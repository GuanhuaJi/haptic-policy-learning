#!/usr/bin/env bash
# Run from repository root. Select one available GPU externally.
set -euo pipefail
handoff=tools/lampshade_force_window_training
root=runs/lampshade_force_window
[[ -f "$handoff/experiments.json" ]] || { echo 'Run from repository root.' >&2; exit 1; }
requested_commit=
if [[ $# -gt 0 ]]; then
  [[ $# == 2 && "$1" == --training-commit ]] || {
    echo "Usage: bash $handoff/train_grouped.sh [--training-commit ORIGINAL_SHA]" >&2; exit 1;
  }
  requested_commit=$2
fi
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
mkdir -p "$root/logs"
# Prevent duplicate grouped schedulers. Do not combine with train_all.sh or manual jobs.
exec 9>"$root/grouped_scheduler.lock"
flock -n 9 || { echo 'Another grouped scheduler holds the lock.' >&2; exit 1; }
python - <<'PY'
import psutil
for process in psutil.process_iter(['pid', 'cmdline']):
    command = process.info['cmdline'] or []
    if any(arg.endswith('/test_robot_flow_trainer_v2.py') for arg in command) and any('lampshade_force_window_training/configs/' in arg for arg in command):
        raise SystemExit(f"Existing lampshade trainer PID {process.info['pid']}; do not start duplicate scheduling.")
PY
current_commit=$(git rev-parse HEAD)
if [[ -f "$root/training_commit.txt" ]]; then
  recorded_commit=$(cat "$root/training_commit.txt")
  [[ -z "$requested_commit" || "$requested_commit" == "$recorded_commit" ]] || {
    echo 'Requested commit disagrees with existing training provenance.' >&2; exit 1;
  }
else
  [[ -z $(find "$root" -name 'ckpt*.pt' -print -quit) ]] || {
    echo 'Existing checkpoints lack training_commit.txt; inspect provenance before proceeding.' >&2; exit 1;
  }
  recorded_commit=${requested_commit:-$current_commit}
fi
[[ "$recorded_commit" =~ ^[0-9a-f]{40}$ ]] || { echo 'Training commit must be a full 40-character SHA.' >&2; exit 1; }
if [[ "$recorded_commit" != "$current_commit" ]]; then
  [[ "$requested_commit" == "$recorded_commit" ]] || {
    echo "Training commit changed. Inspect the diff; only workflow changes may resume with --training-commit $recorded_commit." >&2; exit 1;
  }
  git cat-file -e "$recorded_commit^{commit}"
  while IFS= read -r changed; do
    case "$changed" in
      "$handoff/README.md"|"$handoff/publish_group.py"|"$handoff/train_grouped.sh") ;;
      *) echo "Training-code/config change blocks resume: $changed" >&2; exit 1 ;;
    esac
  done < <(git diff --name-only "$recorded_commit" "$current_commit")
  printf 'Resuming immutable training commit %s; current %s differs only in approved workflow files.\n' "$recorded_commit" "$current_commit"
fi
# Working-tree changes to model/data/config code are never accepted.
while IFS= read -r changed; do
  case "$changed" in
    "$handoff/README.md"|"$handoff/publish_group.py"|"$handoff/train_grouped.sh") ;;
    *) echo "Uncommitted training-code/config change blocks execution: $changed" >&2; exit 1 ;;
  esac
done < <(git diff --name-only HEAD)
printf '%s\n' "$recorded_commit" > "$root/training_commit.txt"
printf '%s\n' "$current_commit" > "$root/orchestration_commit.txt"
date -u +%FT%TZ > "$root/grouped.started_at"
trap 'code=$?; printf "%s\n" "$code" > "$root/grouped.exit_code"; date -u +%FT%TZ > "$root/grouped.finished_at"' EXIT
for group in haptic_fw64_nostate_delta haptic_fw256_nostate_delta haptic_fw64_state_absolute nonhaptic_fw256_nostate_delta; do
  printf 'training_%s\n' "$group" > "$root/grouped.stage"
  pids=()
  for seed in 0 1 2; do
    out="$root/$group/seed$seed"
    mkdir -p "$out"
    if [[ -f "$out/checkpoints/ckpt_final.pt" ]]; then
      python -u "$handoff/publish_group.py" --group "$group" --seed "$seed" --check-only
      echo "Skipping verified completed run: $group seed$seed"
      continue
    fi
    resume=()
    if compgen -G "$out/checkpoints/ckpt_step_*.pt" > /dev/null; then resume=(--resume latest); fi
    (
      set +e
      date -u +%FT%TZ > "$out/started_at"
      python -u scripts/policies/test_robot_flow_trainer_v2.py --config "$handoff/configs/$group/seed$seed.json" "${resume[@]}" >> "$out/train.log" 2>&1
      code=$?
      printf '%s\n' "$code" > "$out/exit_code"
      date -u +%FT%TZ > "$out/finished_at"
      exit "$code"
    ) &
    pids+=("$!")
    printf '%s\n' "$!" > "$out/launcher.pid"
  done
  failed=0
  for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
  [[ "$failed" == 0 ]] || { echo "Training failed in group $group; inspect its seed logs." >&2; exit 1; }
  printf 'publishing_%s\n' "$group" > "$root/grouped.stage"
  python -u "$handoff/publish_group.py" --group "$group" 2>&1 | tee -a "$root/logs/publish_$group.log"
  # Retain only final checkpoints after the complete group's validation/upload.
  for seed in 0 1 2; do
    find "$root/$group/seed$seed/checkpoints" -maxdepth 1 -name 'ckpt_step_*.pt' -type f -print -delete
  done
done
printf 'finalizing_release\n' > "$root/grouped.stage"
python -u "$handoff/publish_results.py" 2>&1 | tee -a "$root/logs/publish_final.log"
printf 'complete\n' > "$root/grouped.stage"
