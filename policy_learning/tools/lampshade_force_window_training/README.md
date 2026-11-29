# Agent handoff: 12 lampshade policies, haptic and force-window comparison

Train the following **four groups, seeds 0/1/2 per group, 100,000 steps per run,
from scratch: 12 final models**. Use the 12 JSON files under `configs/` as written.

| Group / config directory | Successful demonstrations | Raw force frames | State input | Pose actions |
| --- | --- | ---: | --- | --- |
| `haptic_fw64_nostate_delta` | Nov 6 haptic, 50 | 64 (~0.5 s) | Disabled | Delta |
| `haptic_fw256_nostate_delta` | Nov 6 haptic, 50 | 256 (~2 s) | Disabled | Delta |
| `haptic_fw64_state_absolute` | Nov 6 haptic, 50 | 64 (~0.5 s) | Enabled, 20-frame LSTM | Absolute |
| `nonhaptic_fw256_nostate_delta` | Nov 2 non-haptic, 50 | 256 (~2 s) | Disabled | Delta |

These are the additional 12 runs. The previous Nov 2 non-haptic, 64-frame,
no-state/delta three-seed experiment is already a separate task/release; do not
repeat or overwrite it. There are **no 128-frame runs** in this handoff.

All models use both cameras (external + wrist) and measured force/torque.
"Non-haptic" describes how the demonstrations were collected; force input is
still enabled. Force histories are causal **raw ~125 Hz** wrench samples,
before the action/video/state timeline is sampled at 10 Hz. Measured median
first-to-last spans are 0.505 s for 64 frames and 2.045 s for 256 frames in both
batches. Keep the same force encoder architecture for both window lengths.

## 1. Obtain code and environment

Use **JGH** in the following repository and run all commands from its root:

https://github.com/YixiaoWang7/robopolicy

```bash
git clone --branch JGH https://github.com/YixiaoWang7/robopolicy.git
cd robopolicy
# For an existing checkout: switch to JGH and pull without discarding local work.
```

Activate a CUDA-enabled Python environment, then install:

```bash
python -m pip install -e '.[core,vision,train,robot]'
python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
```

Tested environment: Python 3.10, torch 2.11.0+cu128, torchvision 0.26.0+cu128,
transformers 5.9.0, numpy 2.2.6, OpenCV 4.13.0, h5py 3.16.0. Use a compatible
CUDA PyTorch build for your hardware. Model construction needs Hugging Face
access to `facebook/dinov2-small`, or its local cache. Authenticate `gh` for
`YixiaoWang7/robopolicy`; **write permission** is needed for the final model upload.

Everything needed from the other private repositories is included here: the raw
archives are mirrored in this repository's Release, and the standalone converter
is copied into this directory. Access to `fanuc85-datasets` or `FANUC85_Control`
is **not required**. Converter provenance and checksums are in `experiments.json`:
upstream `FANUC85_Control` commit `8abaecfedc341046e708607b4234f628092ac731`,
`processing/convert_fanuc_batch_to_robopolicy.py`, copied byte for byte.

## 2. Download both raw batches from robopolicy

Fixed data Release:

https://github.com/YixiaoWang7/robopolicy/releases/tag/fanuc85-lampshade-training-data-20261102-20261106

```bash
mkdir -p ../fanuc_lampshade_raw
gh release download fanuc85-lampshade-training-data-20261102-20261106 \
  --repo YixiaoWang7/robopolicy --dir ../fanuc_lampshade_raw \
  --pattern '*.zip' --pattern SHA256SUMS.txt --pattern DATASET_PROVENANCE.json
(cd ../fanuc_lampshade_raw && sha256sum -c SHA256SUMS.txt)
unzip -n ../fanuc_lampshade_raw/batch_20261106-153546.zip -d ../fanuc_lampshade_raw
unzip -n ../fanuc_lampshade_raw/batch_20261102-152529.zip -d ../fanuc_lampshade_raw
```

On a retry, preserve existing matching files and download only missing assets
(`gh release download --skip-existing` is also supported); always verify hashes.
The extracted layout must be:

```text
../fanuc_lampshade_raw/
  batch_20261106-153546/batch_metadata.json
  batch_20261106-153546/episode_*/...
  batch_20261102-152529/batch_metadata.json
  batch_20261102-152529/episode_*/...
```

The source archives are unmodified, including all recordings:

| Batch | Collection | Success | Discarded | Incomplete | Archive SHA-256 |
| --- | --- | ---: | ---: | ---: | --- |
| `batch_20261106-153546` | Haptic, lampshade present | 50 | 2 | 0 | `89957ee92291042665734c6d40269759023893cfbafc95ce29982366f279eb24` |
| `batch_20261102-152529` | Non-haptic, lampshade present | 50 | 21 | 9 | `61668ace96d5d0cc25c0045aba820cc158fff6d6fe892b75e9cfe067b0b7701c` |

Collection labels are supplied by the requester. Training includes only the 50
`status=complete`, `outcome=success` episodes of each batch. Do not select all
episode directories blindly. The mirror notes retain the original source URLs.

## 3. Convert and validate the four datasets

```bash
python tools/lampshade_force_window_training/prepare_data.py \
  --raw-root ../fanuc_lampshade_raw
```

This invokes the bundled converter once per group, using 10 Hz, uniform grid,
latest-only state/video matching, quaternion rotation, previous-command state,
no distance/rotation filtering, no additional stride, and the specified raw force
window/action mode. Existing output directories are validated rather than
overwritten. A partial or inconsistent conversion fails; inspect it and use a
fresh output location rather than treating it as ready.

Checks cover all 50 episodes, no skipped successful recordings, action/force
shapes, finite values and monotonic timestamps. The Nov 6 datasets each contain
**5,107** samples; the Nov 2 dataset contains **5,108**. Results go to
`runs/lampshade_force_window/data_validation.json`. Revalidate without conversion:

```bash
python tools/lampshade_force_window_training/prepare_data.py \
  --raw-root ../fanuc_lampshade_raw --validate-only
```

The four dataset directories and 12 configs are listed in `experiments.json`.
Use the checked-in training configs, **not** the generic `converter_only_*.json`
files emitted under the run directory. Changing `model.force_window` alone does
not create longer history; the converted HDF5 windows and feature shapes must
also match. The helper handles all three.

The split uses the repository's existing hash scheme (`val_fraction=0.1`,
`split_seed=5`), which is approximate rather than an exact 10% quota:

- Haptic: **44 train / 6 validation episodes**, identical across its three groups
  and all seeds. One action/window-independent task slug preserves this split.
- Non-haptic: **45 train / 5 validation episodes**, identical to the previous
  64-frame experiment. Its legacy task slug contains `fw64_delta_causal` solely
  to preserve the split; the new HDF5 windows/configs are explicitly **256**.

## 4. Train three seeds in parallel and publish after each group

Run **three seeds concurrently within one group**, then upload that group's
three final checkpoints and three matching resolved configs immediately after
validation. **Do not wait for all 12 models before publishing.** Process groups
in this order:

1. `haptic_fw64_nostate_delta`: haptic, 64 raw force frames, no state, delta actions; seeds 0/1/2.
2. `haptic_fw256_nostate_delta`: haptic, 256 raw force frames, no state, delta actions; seeds 0/1/2.
3. `haptic_fw64_state_absolute`: haptic, 64 raw force frames, state enabled, absolute actions; seeds 0/1/2.
4. `nonhaptic_fw256_nostate_delta`: non-haptic, 256 raw force frames, no state, delta actions; seeds 0/1/2.

Choose an available GPU with enough memory for three independent processes.
One GPU can host all three; multiple GPUs are not required. Do not use the
requester's old GPU indices or restart their stopped local processes.
After data preparation and validation, run from the repository root in a durable
session:

```bash
export CUDA_VISIBLE_DEVICES=0  # choose an available GPU
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
bash tools/lampshade_force_window_training/train_grouped.sh
```

The grouped scheduler records the actual training commit, keeps separate logs
for each seed, waits for all three runs in the current group, and stops on a
training or publication failure. It calls `publish_group.py --group GROUP`
after **each** group, before proceeding to the next. After the fourth group,
`publish_results.py` revalidates all 12 models and finalizes the same release.
Use the grouped scheduler instead of the legacy sequential `train_all.sh`.
Do not run either scheduler concurrently with other jobs for the same configs.

Each model still trains for **100,000 steps** with the checked-in JSON config.
Resume the same run with `--resume latest` when a checkpoint exists; the first
periodic save is at step 10,000. Preserve `training_commit.txt` across retries.
If workflow-only documentation or publishing code changes during training, keep
the recorded original training commit; do not relabel existing models as trained
from the newer commit. Follow the scheduler's explicit resume instructions when
HEAD differs from that recorded commit. After inspecting the diff, explicitly
resume with the recorded SHA; the scheduler permits only changes to this README
and the two grouped workflow scripts, and rejects model/config changes:

```bash
bash tools/lampshade_force_window_training/train_grouped.sh \
  --training-commit "$(cat runs/lampshade_force_window/training_commit.txt)"
```

Do not start this command alongside an already running scheduler. For the active
training started before this workflow update, the recorded model-training commit
is `7da8b4763c04b1bff75557f41e248359d0afe25e`; workflow changes do not change that
provenance.

To publish a completed group manually after a retry:

```bash
python tools/lampshade_force_window_training/publish_group.py \
  --group haptic_fw64_nostate_delta
```

Add `--check-only` to validate its three local finals without staging or uploading.
Publish only once all three seeds in that group pass final validation. Never
upload an in-progress checkpoint as a final model.

Keep logs, metrics and active-run recovery checkpoints. Budget disk space for
periodic checkpoints, 12 final checkpoints and release staging copies. After a
run's final checkpoint passes step/config/seed/finite-weight validation, its older
periodic checkpoints can be removed to reclaim space; preserve the final and logs.
The production configuration's `keep_last_checkpoints` field alone does not
currently enforce retention in the trainer.

All configs otherwise retain the previous setup: 10 Hz, action chunk 16,
image history 2, state history 20 (placeholder only when state is disabled),
frozen DINOv2-small, same transformer and force CNN, batch 16, AMP, LR 1e-4,
cosine schedule with 500-step warmup, 100K steps. State auxiliary losses remain
zero. No state embedding is used by the no-state decoder, although loader/RPC
state fields remain for compatibility.

Delta XYZ labels are `target_position - measured_position` in meters, delta yaw
is wrapped relative to the **previous kept yaw command** and quaternion encoded.
This is not a difference between successive target positions. Absolute models
predict target position and target yaw. Gripper labels remain absolute holding
targets in both modes. Do not initialize any of these runs from previous models.

## 5. Fixed destination and delivery checks

Upload automatically to this **existing** result Release, without asking the
requester for a new destination or creating another tag:

https://github.com/YixiaoWang7/robopolicy/releases/tag/fanuc85-lampshade-haptic-force-window-20261106-12runs

The release starts as a pre-release awaiting results. `publish_group.py`:

1. Loads the current group's three final checkpoints on CPU and requires
   `step=100000`, the correct seeds, exact embedded/resolved/planned config
   agreement, and finite weights.
2. Stages **six assets per group**: three final checkpoints and three matching
   resolved configs. Names are `lampshade_GROUP_seedN_ckpt_final.pt` and
   `lampshade_GROUP_seedN.json`.
3. Uploads only missing assets to the existing release, preserves matching assets
   from earlier groups, rejects conflicts, and verifies GitHub sizes and SHA-256
   digests. Retain local staged assets as evidence for verifying previous uploads.
4. Publishes the same release after the first group (`prerelease=false`,
   `latest=false`) and updates its notes/title to show **3/12, 6/12, 9/12, then
   12/12** models delivered. Notes identify pending groups, data provenance,
   settings, splits and the actual training commit. Publishing the first group
   does not claim that the remaining models are complete.

After all four groups, `publish_results.py` checks the full matrix and the exact
**24 assets**, then finalizes the same release notes. Run
`publish_results.py --check-only` for full local validation without uploading.
Both publishers verify final release metadata and keep the existing tag fixed.

Keep logs/metrics/intermediate checkpoints local; do not put datasets or partial
runs in the model result Release. Offline validation metrics are not physical
robot rollout success rates. The fixed tag anchors this handoff; record the
actual training commit in notes without moving the tag. Earlier model releases
remain separate. If GitHub rejects an upload, retain the validated files and
report the actual error rather than claiming delivery.

Everything the agent needs—data download, conversion, configs, training, resume,
and automatic GitHub delivery—is in this README and its sibling files.

## Original local verification before handoff

All 12 configs loaded against a clean checkout of the committed JGH code.
For each of the four groups, a separate **two-step CPU smoke run** (batch 1,
zero LR warmup for the smoke run only) completed forward/backward/optimizer
updates, one validation batch and final-checkpoint reload with finite weights.
Production configs retain batch 16, AMP, 500-step warmup and 100K steps. At the
time of these original smoke checks, no full training job had been launched on
the requester's machine. These checks verify the
pipeline, not convergence or the other machine's GPU memory/speed.

All converted force windows were independently compared to their raw CSV history;
the 256-frame tails match the 64-frame data. Haptic delta/absolute pose labels
round-trip correctly with identical observations and timing. The non-haptic
256-frame dataset matches yesterday's 64-frame data in actions, state, timestamps,
episode order and trailing 64 force samples. See `verification_results.json`.
