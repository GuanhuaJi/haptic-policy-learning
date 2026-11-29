# Agent handoff: three lampshade policies, no state, delta actions

Train **seeds 0, 1, 2 from scratch, 100,000 steps each**, using only the
**50 successful non-haptic, lampshade-present demonstrations** in
`batch_20261102-152529`. Use the three JSON files in this directory as written;
do not substitute the converter's generic model config.

The policy uses **both cameras + force/torque**, with `model.use_state=false`.
State fields/history remain for loader and checkpoint compatibility, but the
state embedding is replaced by zeros and state auxiliary losses are disabled.
XYZ labels are `target_position - measured_position` (meters), yaw is a delta
from the previous kept yaw command (quaternion encoding), and gripper labels
remain absolute open/closed targets. Do not use absolute pose action labels.

## 1. Code and environment

Use `YixiaoWang7/robopolicy`, branch **JGH**, including this directory. Run all
commands below **from the robopolicy repository root**. For a fresh checkout:

```bash
git clone --branch JGH https://github.com/YixiaoWang7/robopolicy.git
cd robopolicy
```

Activate a working CUDA-enabled Python environment first, then install the
repository extras:

```bash
python -m pip install -e '.[core,vision,train,robot]'
python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'
```

Tested here: Python 3.10, torch 2.11.0+cu128, torchvision 0.26.0+cu128,
transformers 5.9.0, numpy 2.2.6, OpenCV 4.13.0, h5py 3.16.0. Choose a compatible
CUDA PyTorch build for the other machine. The first model construction needs
Hugging Face access to `facebook/dinov2-small`, or an existing local cache.

Also obtain `RyogaYuzawa/FANUC85_Control` for its conversion script. The tested
converter commit is **8abaecfedc341046e708607b4234f628092ac731**. For a fresh copy:

```bash
git clone --branch JGH https://github.com/RyogaYuzawa/FANUC85_Control.git ../FANUC85_Control
git -C ../FANUC85_Control checkout 8abaecfedc341046e708607b4234f628092ac731
```

## 2. Download and convert once

Dataset release:
https://github.com/RyogaYuzawa/FANUC85_Control/releases/tag/dataset-20261102-152529

```bash
mkdir -p ../fanuc_dataset_20261102
gh release download dataset-20261102-152529 --repo RyogaYuzawa/FANUC85_Control \
  --pattern 'batch_20261102-152529.zip' --pattern SHA256SUMS.txt \
  --dir ../fanuc_dataset_20261102
(cd ../fanuc_dataset_20261102 && sha256sum -c SHA256SUMS.txt && unzip batch_20261102-152529.zip)

python ../FANUC85_Control/processing/convert_fanuc_batch_to_robopolicy.py \
  ../fanuc_dataset_20261102/batch_20261102-152529 \
  --output-root datasets/fanuc85_batch_20261102_50success_10hz_fw64_delta_causal \
  --task-slug fanuc85_batch_20261102_50success_10hz_fw64_delta_causal \
  --task 'nonhaptic lampshade demonstration' \
  --hz 10 --time-base grid --state-match latest --video-match latest \
  --action-mode delta --rotation-encoding quat --state-command-mode previous \
  --distance-threshold-m 0 --rotation-threshold-deg 0 --downsample-stride 1 \
  --force-window 64 --config-out /tmp/lampshade_converter_config.json
```

Archive SHA-256:
`61668ace96d5d0cc25c0045aba820cc158fff6d6fe892b75e9cfe067b0b7701c`.
If GitHub access is unavailable, copy that same ZIP and verify this checksum.
The converter selects the 50 `complete`/`success` episodes from batch metadata,
excluding 21 discarded and 9 incomplete episodes. Verify
`datasets/fanuc85_batch_20261102_50success_10hz_fw64_delta_causal/conversion_report.json`:
50 converted episodes, **5,108 samples**, `action_mode=delta`, no skipped episodes.
Never convert the 80 episode folders blindly or reuse an absolute-action dataset.

## 3. Train the three configs

The checked-in configs use paths relative to the repo root, so no `/home/guanhua`
paths need to be copied. If storing data elsewhere, edit only `dataset.data_dir`
and, if desired, `logging.out_dir`; keep the task slug unchanged.

Example: sequential runs on the GPU selected by the other machine's agent:

```bash
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES=0  # choose an available physical GPU there
mkdir -p runs/lampshade_nostate_delta
git rev-parse HEAD > runs/lampshade_nostate_delta/training_commit.txt
for seed in 0 1 2; do
  python scripts/policies/test_robot_flow_trainer_v2.py \
    --config "tools/lampshade_nostate_delta_training/seed${seed}.json" || exit 1
done
```

Parallel execution is also valid if resources permit: run the same three commands
in separate sessions. Use durable sessions/log files; do not launch duplicates.
The previous machine's GPU index and training ETA do not apply to the new machine.

Settings are otherwise unchanged: 10 Hz, action chunk 16, image history 2,
force window 64 raw ~125 Hz wrench samples (~0.5 s), batch 16, AMP, LR 1e-4,
100K steps. The episode split is identical across seeds: **45 train / 5 validation**,
`split_seed=5`. Do not initialize from the previous absolute-action checkpoints.
If a saved checkpoint exists, resume with the same config and `--resume latest`.
The first periodic checkpoint is saved at step 10,000.

## 4. Automatically upload to the existing GitHub release after training

**After all three seeds finish, automatically upload the validated final models
and configs to this existing release:**

https://github.com/YixiaoWang7/robopolicy/releases/tag/fanuc85-lampshade-nostate-delta-20261102-3seeds

This fixed destination already exists as a pre-release marked
"awaiting training results". Complete the upload and verification as part of the
training task. Keep the same release/tag/URL; do not create another release or
wait for the requester to ask for a new link. GitHub CLI authentication needs write
permission to upload assets and edit this repo's release; read-only access is
not enough.

1. Verify each `runs/lampshade_nostate_delta/seedN/checkpoints/ckpt_final.pt`
   loads on CPU, contains `step=100000`, and has the correct seed in its embedded
   `run_config`. Check that the matching `run_config.resolved.json` also has that
   seed, `model.use_state=false`, `model.use_force=true`, and the delta dataset
   task slug. Do not publish partial or failed runs as final models.
2. Copy only the following six files into the staging directory
   `runs/lampshade_nostate_delta/release_assets/`, renaming them as follows:

   | Source under `seedN/` | Release asset name (N = 0, 1, 2) |
   | --- | --- |
   | `checkpoints/ckpt_final.pt` | `lampshade_nostate_delta_seedN_ckpt_final.pt` |
   | `run_config.resolved.json` | `lampshade_nostate_delta_seedN.json` |

   The release must contain exactly these three final checkpoint/config pairs.
   Keep plots, logs, metrics, intermediate checkpoints, and datasets out of the
   release assets. Retain logs and metrics locally for inspection.
3. Write `runs/lampshade_nostate_delta/release_notes.md` describing the source
   dataset release, 50 success episodes (45 train / 5 val), seeds 0/1/2, 100K steps,
   no state conditioning, vision + force inputs, delta action conventions, 10 Hz,
   chunk 16, and the recorded training commit. Say explicitly that offline
   validation metrics are not robot rollout success rates. The existing tag
   anchors the handoff revision; record the actual training commit in the notes
   without moving or recreating the tag. The earlier absolute/state-conditioned
   model release is a different release and should remain unchanged.
4. Upload the six assets to the already-created release:

```bash
repo=YixiaoWang7/robopolicy
tag=fanuc85-lampshade-nostate-delta-20261102-3seeds
assets_dir=runs/lampshade_nostate_delta/release_assets
gh release upload "$tag" "$assets_dir"/*.pt "$assets_dir"/*.json --repo "$repo"
gh release view "$tag" --repo "$repo" --json assets,isDraft,isPrerelease
```

Before marking the results complete, verify there are exactly six assets, with byte
sizes and GitHub SHA-256 digests matching the local staged files. Use
`sha256sum "$assets_dir"/*` and the release asset metadata/API for this comparison.
If resuming an interrupted upload, compare existing asset digests and upload
only missing files. Preserve matching files uploaded by a collaborator; do not
silently overwrite a different file with the same name. After every asset passes
verification, update the existing release notes and mark the results complete:

```bash
gh release edit "$tag" --repo "$repo" --prerelease=false --latest=false \
  --title 'FANUC85 lampshade: no state, delta actions, 3 seeds at 100K' \
  --notes-file runs/lampshade_nostate_delta/release_notes.md
gh release view "$tag" --repo "$repo" --json url,isDraft,isPrerelease,assets
```

Confirm `isDraft=false` and `isPrerelease=false`, and verify the six assets again.
Report completion using the same fixed URL above; the requester already has it.
If GitHub rejects the upload because of missing write permissions, retain the
verified files and report the specific permission error. Do not claim that the
model assets were delivered until upload and verification actually succeed.

For later robot deployment, use the matching config and `--action-mode delta
--rotation-encoding quat --control-hz 10`; existing server/client code supports it.
Do not enable absolute mode or lock the yaw for this rotating task.

Validation: all three configs were loaded against committed JGH code in a clean
checkout; a one-step CPU training smoke test (batch size 1) completed successfully.
