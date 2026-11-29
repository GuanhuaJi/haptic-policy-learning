# Agent handoff: 40 non-haptic/no-lampshade demonstrations, seeds 0/1/2

Train **three new models from scratch, random seeds 0, 1 and 2, 100,000 steps each**.
Use exactly the **40 selected successful non-haptic demonstrations without the
lampshade** from `batch_20261109-151755`. This is the contact-height SD <=5 mm subset,
not the original 50-demo experiment. Do not reuse its trained checkpoints.

Use the checked-in `seed0.json`, `seed1.json`, `seed2.json` here. Inputs and targets
match the previous state-enabled experiment: **external and wrist cameras,
20-frame state LSTM, measured force/torque window 64 raw samples (~0.5 s at 125 Hz),
absolute pose/quaternion and gripper actions**. “Non-haptic” describes human data
collection; the policy still receives force. Training is 10 Hz with action chunk 16,
batch 16, two loader workers, AMP, frozen DINOv2-small, LR 1e-4, cosine decay and
500-step warmup. Both state auxiliary losses remain zero.

## Data selection and validation split

`selection.json`, `selected 40.csv`, `selected_episode_ids.txt` and `excluded10.csv`
fix the exact selection. First contact is corrected force magnitude >3 N for at
least 80 ms after 40 ms Gaussian smoothing; height is measured TCP Z. Select the
largest number of successes with sample SD <=5 mm, with minimum variance breaking
ties. The selected 40 have mean Z **-106.755 mm**, sample SD **4.955 mm**, range
[-114.012,-96.553]mm. The best possible 41 have SD 5.164 mm. This criterion is
**sample standard deviation**, not an individual +/-5 mm cutoff (that would be
another subset).

Preserve the original task slug and original demo identities so the existing
hash split (`val_fraction=0.1`, `split_seed=5`) is retained. All three seeds use
**36 training /4 validation** episodes; validation is disjoint by episode.
Validation episodes are000010,000011,000014,000038. The 40-demo SD criterion applies
to the full selected set: the 36 training episodes alone have SD **5.095 mm**, the
four validation episodes 3.853 mm. Do not claim the optimizer's36-demo subset has
SD <=5 mm. Normalization stats must be computed afresh on this dataset, never
copied from the original 50-demo run. The original task slug contains “50success”
only to preserve split hashes; the prepared dataset really contains40 episodes.

## 1. Checkout and environment

Pull the latest **JGH** branch of:
https://github.com/YixiaoWang7/robopolicy

```bash
git clone --branch JGH https://github.com/YixiaoWang7/robopolicy.git
cd robopolicy
python -m pip install -e '.[core,vision,train,robot]'
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'
```

For an existing checkout, switch to JGH and pull using a clean working tree.
Run all subsequent commands from the repository root in a CUDA Python environment.
The local verification used Python 3.10, torch 2.11.0+cu128, numpy 2.2.6, h5py 3.16,
OpenCV 4.13 and transformers 5.9. Use a compatible CUDA build for your GPUs.
DINOv2-small requires the `facebook/dinov2-small` Hugging Face weights or a cache.
GitHub CLI (`gh`) needs robopolicy read/write access for download/upload. No access
to the original dataset or control repositories is required.

## 2. Download the exact 40-demo raw subset

Data mirror in robopolicy:
https://github.com/YixiaoWang7/robopolicy/releases/tag/fanuc85-no-lampshade-nonhaptic-sd5-40-data-20261112

```bash
mkdir -p ../fanuc_dataset_20261109_sd5_40
gh release download fanuc85-no-lampshade-nonhaptic-sd5-40-data-20261112 \
  --repo YixiaoWang7/robopolicy --dir ../fanuc_dataset_20261109_sd5_40 --skip-existing
(cd ../fanuc_dataset_20261109_sd5_40 && sha256sum -c SHA256SUMS.txt)
unzip -n ../fanuc_dataset_20261109_sd5_40/batch_20261109-151755_sd5_40.zip \
  -d ../fanuc_dataset_20261109_sd5_40
```

Archive SHA-256:
`c5dd4b1a699b100ac1c707dcf53510b3d1ff3bb39fd5dc97c6d65deac679363d`.
The archive contains only the 40 selected original episode folders and anchor,
plus selection metadata. Episode contents are unchanged. Batch metadata is
rewritten to selected successes and relative paths for portability. Source:
https://github.com/Jaackwaang/fanuc85-datasets/releases/tag/dataset-20261109-151755
(recorded for provenance; the agent only needs the robopolicy mirror).

## 3. Convert and validate

```bash
python tools/no_lampshade_nonhaptic_sd5_40_training/prepare_data.py \
  --raw-root ../fanuc_dataset_20261109_sd5_40
```

The pinned bundled converter uses 10 Hz uniform grid, latest-only state/video,
absolute actions with quaternion rotation, previous-command yaw/gripper state,
no distance/rotation filtering, stride 1, raw force window 64. The helper restores
original demo identities and verifies the exact selection/split, every force
window against causal raw samples, absolute targets, previous state commands,
finite arrays and source video readability. It rejects unexpected/skipped demos.
Expected: **40 episodes, 4,123 aligned samples, 36 train / 4 validation, 8-D actions,
force shape (64,6)**. Results go to
`runs/no_lampshade_nonhaptic_sd5_40_state20_fw64/data_validation.json`.

Existing output is validated, not overwritten. Add `--validate-only` to recheck.
If conversion was interrupted, inspect the failure and regenerate in a fresh
location; do not train from partial output. Use the production `seedN.json`
configs, not the converter's generic `converter_only.json`.

## 4. Train and automatically upload

Allocate **three GPUs, one seed per GPU**, and run in tmux or another durable
session. Substitute available physical GPU indices or UUIDs:

```bash
python tools/no_lampshade_nonhaptic_sd5_40_training/train.py --dry-run --gpus 0,1,2
python tools/no_lampshade_nonhaptic_sd5_40_training/train.py --gpus 0,1,2
```

The scheduler also accepts one or two GPUs and queues remaining seeds:

```bash
python tools/no_lampshade_nonhaptic_sd5_40_training/train.py --gpus 0
```

It resolves physical GPUs to UUIDs, runs one model per selected GPU, validates
configs/data before launch, records the actual code commit, prevents duplicate
schedulers, logs per seed, resumes periodic checkpoints and skips only verified
100K-step finals. Keep the original code/config commit when resuming. A failed
seed stops new launches while already running jobs finish; no publication until
all three finals pass validation. It handles SIGINT/SIGTERM for its own jobs.
Outputs are under `runs/no_lampshade_nonhaptic_sd5_40_state20_fw64/seedN/`.
Check `train.log` and the root `status.json`; periodic checkpoints start at 10K.

**After training, the scheduler automatically uploads all three final checkpoints
and matching resolved configs to the existing fixed Release:**
https://github.com/YixiaoWang7/robopolicy/releases/tag/fanuc85-no-lampshade-nonhaptic-sd5-40-state20-fw64-20261112-3seeds

Do not create another Release, move its tag or wait for the requester to ask for
a new link. Upload exactly six model assets (N=0,1,2):

- `no_lampshade_nonhaptic_sd5_40_state20_fw64_seedN_ckpt_final.pt`
- `no_lampshade_nonhaptic_sd5_40_state20_fw64_seedN.json`

The publisher checks 100K steps, seeds, planned/resolved/embedded config equality,
finite weights and processor stats. Matching remote files are preserved;
conflicts are rejected. It verifies remote sizes and SHA-256 and marks the same
Release complete only after all six assets are verified. It records the actual
training commit without moving the fixed handoff tag. Keep logs, intermediate
checkpoints and datasets out of model assets. Upload retries/local checks:

```bash
python tools/no_lampshade_nonhaptic_sd5_40_training/publish_results.py --check-only
python tools/no_lampshade_nonhaptic_sd5_40_training/publish_results.py
```

This README includes data download, conversion, configs, training and automatic
GitHub delivery; the agent can follow it end to end. Offline validation does not
measure physical robot success rate.

## Local verification

See `verification_results.json`. Clean committed JGH model code was used to
validate the 40-demo conversion and production configs and run each seed for two
CPU training steps, with batch 16, two loader workers and validation/checkpoint
reload. Smoke configs disable AMP and warmup; production stays AMP/500 warmup/
100K steps. Retained HDF5 arrays match the corresponding original 50-demo arrays
exactly. These checks establish that the pipeline runs, not convergence or GPU
speed/memory. Full training has not been launched locally.
