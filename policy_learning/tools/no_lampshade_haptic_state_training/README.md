# Agent handoff: haptic, no lampshade, state-conditioned policies

**Superseded for new scheduling:** the requester now wants six seeds for this
condition and a four-GPU, four-condition consolidated workflow. Use
`tools/lamp_four_conditions_6seeds_training/README.md` for the current task.
Do not launch this three-seed script alongside that scheduler for the same seeds.

Train **three models, seeds 0/1/2, from scratch for 100,000 steps each**, using
only the **50 successful haptic demonstrations with the lampshade removed**
in `batch_20261110-162507`. Use `seed0.json`, `seed1.json`, and `seed2.json` in this
directory. This is one configuration with three seeds, not the earlier 12-run
lampshade/force-window comparison.

The inputs are **both cameras + robot state + measured force/torque**. State is
enabled with a **20-frame LSTM history**, force window is **64 raw samples**
(~0.5 seconds at ~125 Hz), and pose actions are **absolute**, quaternion encoded.
Gripper actions are absolute holding targets. "Non-haptic" describes data
collection; it does not disable the recorded force input. Collection condition
(haptic / no lampshade) is supplied by the requester.

## 1. Code and environment

Pull the latest **JGH** branch from:

https://github.com/YixiaoWang7/robopolicy

For a fresh checkout:

```bash
git clone --branch JGH https://github.com/YixiaoWang7/robopolicy.git
cd robopolicy
```

Run every command below from the robopolicy repository root. Activate a working
CUDA-enabled Python environment, then install:

```bash
python -m pip install -e '.[core,vision,train,robot]'
python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
```

Tested environment: Python 3.10, torch 2.11.0+cu128, torchvision 0.26.0+cu128,
transformers 5.9.0, numpy 2.2.6, OpenCV 4.13.0, h5py 3.16.0. Use a compatible
CUDA PyTorch build on the training machine. Frozen DINOv2-small needs access to
`facebook/dinov2-small` on Hugging Face, or an existing local cache.

Authenticate GitHub CLI with access to robopolicy. Uploading final results needs
**write permission**. Access to the other private dataset/control repos is not
needed: raw data is mirrored below, and the converter is already included at
`tools/lampshade_force_window_training/convert_fanuc_batch_to_robopolicy.py`.
Its provenance/checksum is recorded in `experiment.json`.

## 2. Download and verify the raw batch

Download from this robopolicy data Release:

https://github.com/YixiaoWang7/robopolicy/releases/tag/fanuc85-no-lampshade-haptic-data-20261110

```bash
mkdir -p ../fanuc_dataset_20261110
gh release download fanuc85-no-lampshade-haptic-data-20261110 \
  --repo YixiaoWang7/robopolicy --dir ../fanuc_dataset_20261110 \
  --pattern 'batch_20261110-162507.zip' --pattern SHA256SUMS.txt \
  --pattern DATASET_PROVENANCE.json
(cd ../fanuc_dataset_20261110 && sha256sum -c SHA256SUMS.txt)
unzip -n ../fanuc_dataset_20261110/batch_20261110-162507.zip -d ../fanuc_dataset_20261110
```

If retrying a download, preserve matching files and fetch only missing assets
(`gh release download --skip-existing`); verify hashes again before extraction.
The archive SHA-256 is:

`657daef5a69725b351cccb70fb8019822530fa3862b688f7b52fbe688e79179a`

Expected layout:
`../fanuc_dataset_20261110/batch_20261110-162507/batch_metadata.json`, with
`episode_*` folders beside that metadata file. The unmodified source archive
preserves **57 recordings: 50 success, 0 discarded, 7 incomplete**. Train only
the 50 `status=complete`, `outcome=success` episodes; do not blindly use all folders.

Original source, recorded for provenance only:
https://github.com/Jaackwaang/fanuc85-datasets/releases/tag/dataset-20261110-162507

## 3. Convert and validate once

```bash
python tools/no_lampshade_haptic_state_training/prepare_data.py \
  --raw-root ../fanuc_dataset_20261110
```

The helper runs the bundled converter with **absolute** actions, quaternion
rotation, previous-command state, 10 Hz uniform grid, latest-only state/video
matching, no distance/rotation filtering, stride 1, and force window 64. Existing
datasets are validated rather than overwritten. A failed/incomplete conversion
must be inspected and regenerated in a fresh location. Wait for archive extraction
to finish before running the helper; batch metadata and all required files must exist.

Expected result: **50 episodes, 5,366 samples, zero skipped successful episodes**,
action dimension 8 and force shape `(64, 6)`. The checks compare every force
window to causal raw CSV samples, absolute position labels to recorded targets,
and state yaw/gripper to the previous command. All 50 source video pairs must
open. Results are saved to `runs/no_lampshade_haptic_state20/data_validation.json`.

Recheck without conversion:

```bash
python tools/no_lampshade_haptic_state_training/prepare_data.py \
  --raw-root ../fanuc_dataset_20261110 --validate-only
```

Train using the checked-in `seedN.json` files. The converter's generic
`converter_only.json` is not the requested training configuration.

## 4. Train three seeds and automatically upload the final models

Choose an available GPU and run in a durable session, for example tmux:

```bash
export CUDA_VISIBLE_DEVICES=0  # choose an available GPU on your machine
bash tools/no_lampshade_haptic_state_training/train_and_release.sh
```

This starts **all three seeds in parallel on the selected GPU**, logs each seed,
waits for all three, validates the final checkpoints, and **automatically uploads
the final results to the fixed Release below**. It records the actual training
commit, prevents duplicate schedulers, resumes periodic checkpoints, and skips
verified completed runs. Do not run the scheduler alongside manual jobs for the
same configs. Keep code/configs at the original training commit when resuming.

If three concurrent seeds do not fit, run them sequentially:

```bash
PARALLEL_SEEDS=1 bash tools/no_lampshade_haptic_state_training/train_and_release.sh
```

Outputs: `runs/no_lampshade_haptic_state20/seedN/` contains `train.log`,
`run_config.resolved.json`, metrics, and checkpoints. The first periodic save is
at step 10,000. Preserve logs and final results if a training/upload step fails.
Re-running the script resumes training and/or retries verified missing uploads.

Settings otherwise match the previous state-enabled setup: 10 Hz, chunk 16,
image history 2, state history 20, frozen DINOv2-small, same transformer/force CNN,
batch 16, AMP, LR 1e-4, cosine decay with 500-step warmup, 100K steps. Both state
auxiliary losses remain zero. Input yaw/gripper use previous commands, avoiding
same-step action-label leakage into state. Keep absolute output mode; do not
substitute delta-action datasets/checkpoints.

The existing hash-based split (`val_fraction=0.1`, `split_seed=5`) assigns this
batch **43 training / 7 validation episodes**, identical across all seeds. All 50
successful recordings are accounted for; the validation fraction is approximate,
not an exact episode quota: here 43 of the 50 successful trajectories update
model weights and seven are held out from gradient updates. `experiment.json` records the validation demo keys.

## 5. Fixed result Release

The upload destination is already created:

https://github.com/YixiaoWang7/robopolicy/releases/tag/fanuc85-no-lampshade-haptic-state20-20261110-3seeds

Do not create another Release, move its tag, or wait for the requester to ask
for a new link. After all three runs finish, `publish_results.py` requires
`step=100000`, correct seeds, exact planned/resolved/embedded config agreement,
and finite weights. It uploads exactly **six files**:

- `no_lampshade_haptic_state20_seedN_ckpt_final.pt`
- `no_lampshade_haptic_state20_seedN.json`

Here N is 0, 1, or 2; the JSON is the matching **resolved training config**.
Keep datasets/logs/plots/intermediate checkpoints out of the model assets. The
script preserves matching existing uploads, rejects conflicts, verifies every
remote asset's size and SHA-256, then updates notes and marks the same Release
complete with `prerelease=false`, `latest=false`. Earlier releases stay separate.

For a manual publication retry or local-only verification:

```bash
python tools/no_lampshade_haptic_state_training/publish_results.py --check-only
python tools/no_lampshade_haptic_state_training/publish_results.py
```

Record the actual training commit in the notes without retargeting the fixed
tag. Offline validation metrics are not robot rollout success rates. If GitHub
rejects an upload, keep the validated files and report the error; do not claim
delivery before verification succeeds.

The agent can complete data download, conversion, three-seed training, and
automatic GitHub delivery using this README alone and the files it references.

## Local verification before handoff

All three production configs loaded against clean committed JGH code. Each seed
completed a two-step **CPU** smoke run with **batch 16 and two loader workers**,
one validation batch, finite losses/weights, optimizer updates and checkpoint
reload with exact resolved/embedded config agreement. Only smoke configs used
two steps, disabled AMP and zero LR warmup; production configs retain AMP,
500-step warmup and 100K steps. Full training for this batch has not been launched
locally. These checks verify the pipeline, not convergence, GPU memory or speed.
See `verification_results.json` for the data and smoke-test results.
