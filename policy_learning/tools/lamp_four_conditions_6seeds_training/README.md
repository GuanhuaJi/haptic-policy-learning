# Four lamp conditions: six state-conditioned policies each

Use **four physical GPUs** to train **15 additional models**, retaining the nine
already completed models. Final delivery is **24 models: six seeds (0–5) for each
of four conditions**. Every model uses **both cameras + state20 LSTM + force
window64 + absolute actions**, 100,000 steps from scratch per new seed. This
supersedes the separate pending three-seed haptic/no-shade handoff.

**Finish and upload each priority group before starting the next group:**

| Priority | Condition / config directory | Source batch | Reuse seeds | Train now | Train / validation trajectories |
| ---: | --- | --- | --- | --- | --- |
| 1 | `haptic_without_shade` | `batch_20261110-162507` | None | **0,1,2,3,4,5** | 43 / 7 |
| 2 | `nonhaptic_without_shade` | `batch_20261109-151755` | 0,1,2 | **3,4,5** | 44 / 6 |
| 3 | `haptic_with_shade` | `batch_20261106-153546` | 0,1,2 | **3,4,5** | 44 / 6 |
| 4 | `nonhaptic_with_shade` | `batch_20261102-152529` | 0,1,2 | **3,4,5** | 45 / 5 |

Each batch has 50 successful trajectories, split as shown. Only training
trajectories update model weights. The existing hash-based split
(`val_fraction=0.1`, `split_seed=5`) is approximate. Exact task slugs, episode
order and validation IDs are preserved from each matching earlier experiment;
all seeds in a condition use its same split. The processor retains the current
normalization behavior (statistics computed over the full converted dataset),
so validation is withheld from optimizer updates but is not a preprocessing-
statistics holdout.

The 15 JSON files under `configs/` are the complete **new-training** list. The
other three groups' seeds0/1/2 already exist and match state/force64/absolute.
Those nine final checkpoint/config pairs have already been mirrored byte for
byte into the consolidated result release. Source tags, names, digests and CPU
verification are in `experiment.json`. They are not the no-state/delta or
256-frame-force ablations.

## Code and environment

Pull the latest **JGH** branch from:

https://github.com/YixiaoWang7/robopolicy

```bash
git clone --branch JGH https://github.com/YixiaoWang7/robopolicy.git
cd robopolicy
```

Run all commands from the repo root in a clean checkout/worktree. Activate a
CUDA-enabled environment, then install:

```bash
python -m pip install -e '.[core,vision,train,robot]'
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'
```

Tested: Python3.10, torch2.11.0+cu128, torchvision0.26.0+cu128, transformers5.9.0,
NumPy2.2.6, OpenCV4.13.0, h5py3.16.0. Choose a CUDA build compatible with your
GPUs. Model construction needs `facebook/dinov2-small` download access or cache.
GitHub CLI authentication needs robopolicy access and **write permission** for
uploads. No access to the other private dataset/control repos is required.

## One release containing all four datasets

https://github.com/YixiaoWang7/robopolicy/releases/tag/fanuc85-lamp-four-conditions-data-20261110

```bash
mkdir -p ../lamp_four_conditions_raw
gh release download fanuc85-lamp-four-conditions-data-20261110 \
  --repo YixiaoWang7/robopolicy --dir ../lamp_four_conditions_raw \
  --pattern '*.zip' --pattern SHA256SUMS.txt --pattern DATASET_PROVENANCE.json
(cd ../lamp_four_conditions_raw && sha256sum -c SHA256SUMS.txt)
for batch in batch_20261110-162507 batch_20261109-151755 batch_20261106-153546 batch_20261102-152529; do
  unzip -n "../lamp_four_conditions_raw/$batch.zip" -d ../lamp_four_conditions_raw
done
```

For retries, preserve matching files (`--skip-existing` is supported) and verify
hashes again. **Wait until extraction finishes** before conversion. Original
archives retain failures and incomplete recordings; select only `status=complete`,
`outcome=success` episodes. Collection-condition labels are supplied by requester.

## Convert and validate

```bash
python tools/lamp_four_conditions_6seeds_training/prepare_data.py \
  --raw-root ../lamp_four_conditions_raw
```

The bundled converter uses 10Hz, absolute quaternion actions, previous-command
state, latest-only state/video matching, force window64, no motion thresholds
and stride1. Existing outputs are fully validated rather than overwritten;
inspect partial outputs and regenerate in a fresh location. Train from the
checked-in configs, not generic `converter_only_*.json` files.

| Condition | Success episodes | Aligned samples |
| --- | ---: | ---: |
| Haptic, no shade | 50 | 5,366 |
| Non-haptic, no shade | 50 | 5,116 |
| Haptic, with shade | 50 | 5,107 |
| Non-haptic, with shade | 50 | 5,108 |

Validation checks every episode, finite 8D actions and 64x6 force windows,
causal raw history, absolute position targets, previous yaw/gripper state,
video readability, expected counts and exact held-out IDs. Results go to
`runs/lamp_four_conditions_state20_fw64_6seeds/data_validation.json`.
Use `--validate-only` to recheck, or `--group CONDITION` to prepare one condition.
All converter/validator code is included in robopolicy.

## Four-GPU priority scheduler

Choose four available physical GPUs on the training machine. Preview, then run
in a durable session such as tmux:

```bash
python -u tools/lamp_four_conditions_6seeds_training/train.py \
  --gpus 0,1,2,3 --dry-run
python -u tools/lamp_four_conditions_6seeds_training/train.py --gpus 0,1,2,3
```

This runs **one independent seed per GPU**, up to four concurrently. In priority1
it launches four seeds, then assigns seeds4/5 to slots as they free. It waits for
all six, verifies/uploads that group, then proceeds to priorities2,3,4. Those
stages each have three new seeds and use three GPUs; the fourth is idle to
preserve the requested strict group order. This is independent model training,
not four-GPU DDP for a single model. GPU UUIDs may be supplied instead of indices;
physical indices are resolved to UUIDs before worker launch.

The scheduler records the actual training commit, takes a lock, checks the nine
reused remote pairs, resumes periodic checkpoints and validates/skips locally
completed new runs. Re-run the same command after interruption, using the same
training code/config commit. The first save is at step10000. Logs/checkpoints:
`runs/lamp_four_conditions_state20_fw64_6seeds/CONDITION/seedN/`.
`status.json` records stages, GPU UUIDs, PIDs and job exits.

A failed run or invalid checkpoint stops pending work and blocks later groups;
already-running seeds finish and retain their results. SIGINT/SIGTERM stops only
this scheduler's own active process groups. Do not run older handoffs alongside
this workflow for the same seeds. If the earlier haptic/no-shade seed0/1/2 jobs
have already started, inspect and coordinate them before launching duplicates;
never count two runs of the same seed as distinct seeds. The new plan is six
seeds0–5 for that condition and only seeds3–5 for every other condition.

## Settings to preserve

100K steps from scratch, batch16, 10Hz, action chunk16, image history2, state
history20 with one-layer LSTM hidden24, raw ~125Hz six-axis force/torque window64
(~0.5s), frozen DINOv2-small with random224 crop from256, same transformer head,
AMP, LR1e-4, cosine decay with500-step warmup, clip1.0, zero state auxiliary
losses. State is enabled in every run. Force uses the same separate temporal CNN,
not the state LSTM. Absolute XYZ/yaw targets are quaternion encoded; gripper
outputs absolute holding targets. Input yaw/gripper use previous commands.

Preserve task slugs because they affect split assignment and task filtering.
The old non-haptic/shade config includes the no-op `camera_ablation=none`; new
configs omit it and preserve the same default behavior. Reused files retain their
original embedded/resolved config bytes and source provenance.

## One fixed result release for all 24 models

https://github.com/YixiaoWang7/robopolicy/releases/tag/fanuc85-lamp-four-conditions-state20-fw64-6seeds-20261110

This release starts with **nine verified reused models (18 assets)**. The
scheduler **automatically uploads each completed priority group** to this same
URL. The first haptic/no-shade group is available before lower-priority training.
The final release contains exactly **48 assets**: a final checkpoint and matching
resolved JSON for every condition and seed0–5:

```text
lamp_CONDITION_state20_fw64_seedN_ckpt_final.pt
lamp_CONDITION_state20_fw64_seedN.json
```

`publish_results.py` requires CPU reload, step100000, correct seed/configs and
finite weights. It preserves matching uploads, rejects conflicts and verifies
remote sizes/SHA-256. It updates progress notes and keeps the release a pre-release
until all24 pairs are present and verified, then marks it complete without
changing the latest release. It rechecks all15 new local final runs before the
final completion audit; retain those checkpoints until verification finishes.
Keep logs/plots/intermediate checkpoints/datasets out of model assets.

Publication retry or check:

```bash
python tools/lamp_four_conditions_6seeds_training/publish_results.py \
  --group haptic_without_shade --check-only
python tools/lamp_four_conditions_6seeds_training/publish_results.py \
  --group haptic_without_shade
```

Keep the fixed tag/URL and record the actual new-training commit in notes without
retargeting it. Offline validation is not robot rollout success rate. If upload
fails, retain validated outputs and retry; do not claim delivery before remote
verification. The requester already has this URL and does not need a new link.

`message.txt` is the forwardable English request. Data downloads, conversion,
15 configs, four-GPU scheduling, reuse, resume and automatic publication are all
specified here and in the referenced files.

## Local verification

The nine reused checkpoints were downloaded/source-hash checked, CPU loaded and
verified at step100000 with matching original configs and finite weights. All
15 new configs were parsed against clean committed code, preserving the exact
per-condition splits. Each of the four groups completed a separate two-step CPU
smoke run with batch16, two loader workers, a validation batch, optimizer updates
and checkpoint reload. The real final-model validator rejected those two-step
weights as incomplete. Temporary smoke configs disabled AMP and shortened the
warmup; production configs retain the original settings. No full new training
was started locally. Scheduler CPU tests cover four-slot refilling, condition
barriers, failed-seed draining and invalid-checkpoint handling. Results are in
`verification_results.json`.
