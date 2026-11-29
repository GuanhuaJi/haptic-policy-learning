# FANUC recordings → dataset → trained policy

End-to-end recipe: convert a recorded FANUC batch into a trainable dataset,
then train flow policies on it. Companion doc: [offline_eval.md](offline_eval.md)
for evaluating the results without a robot.

Everything below runs inside `/home/guanhua/robopolicy` with
`~/miniconda3/envs/robopolicy/bin/python` unless noted otherwise.

---

## 1. Convert a recorded batch into a dataset

Converter script (lives in the FANUC85_Control repo):

```
/home/guanhua/FANUC85_Control/processing/convert_fanuc_batch_to_robopolicy.py
```

It reads a `batch_*/episode_*` directory tree (`robot_control.csv` + camera
mp4s), keeps only `cmd_sent==1` rows of complete episodes, time-aligns
state/video, and writes the small-files dataset (hdf5 shards + video shards)
that the training dataloader consumes.

### Recommended recipes (current best practice)

**A. Uniform 5 Hz, absolute actions** — matches deployment at `--control-hz 5`:

```bash
~/miniconda3/envs/robopolicy/bin/python \
  /home/guanhua/FANUC85_Control/processing/convert_fanuc_batch_to_robopolicy.py \
  /path/to/batch_YYYYMMDD-HHMMSS \
  --output-root datasets/<slug> --task-slug <slug> \
  --hz 5 --time-base grid \
  --action-mode absolute \
  --distance-threshold-m 0 --rotation-threshold-deg 0 --downsample-stride 1 \
  --force-constant-yaw 40 \
  --no-force \
  --overwrite \
  --config-out datasets/<slug>/run_config.resolved.json
```

**B. Distance-resampled (2 mm), absolute** — same command but:

```
  --hz 30 --distance-threshold-m 0.002
```

Distance resampling keeps a sample only after ≥2 mm of motion: it removes
dwell samples (human pauses) and de-biases slow segments. It gave the best
offline results on the MSC task (`a2_dist2mm_haptic`). Deployment then treats
actions as waypoints (one per control step — unchanged client command).

### Flag notes

| Flag | Why |
|---|---|
| `--action-mode absolute` | absolute board-frame targets self-correct at deploy (delta accumulates drift). Current default choice. |
| `--force-constant-yaw 40` | **required for data collected with the gripper physically locked** (e.g. `--orient-aim 40 0`): the recorded `target_yaw_deg` swings but was never executed; this overrides it with the true constant yaw. Set to whatever yaw you lock at deploy. |
| `--no-force` | vision-only dataset. For force policies drop this and use `--force-window 64` (64 raw ~125Hz wrench samples per step). |
| `--hz` | pick so the per-step motion clears the robot's ~0.5 mm deadband with margin. 30 Hz is always too fine (~0.5 mm/step → stalling). Check a new batch with a quick speed analysis; 5 Hz has been right for ~20–30 mm/s pen speeds. |
| `--config-out` | write it somewhere writable (default path may point at another machine's home). |

The converter prints per-episode sample counts and writes
`conversion_report.json` + `dataset_manifest.json` under `--output-root`.
Sanity-check the report: episode count, samples, `action_mode`.

### Causal command observations (20261002 retraining)

The converter now defaults to `--state-command-mode previous`. For each final
sample `t`, keep measured XYZ, images and force at `t`, but use the previous
sample's commanded yaw and gripper target as state. The action remains the
current target. For example, commands `[20, 30, 40]` degrees with an initial
anchor of 10 degrees produce state yaw `[10, 20, 30]`, not `[20, 30, 40]`.
Shifting is performed after motion filtering and stride selection. Delta-yaw
labels use the same predecessor. This avoids supplying the answer as an input.

The initial yaw comes from a sent command strictly before the first sample,
otherwise `--initial-yaw-deg`, otherwise an episode/batch `anchor.json`. If none
exists the episode is rejected instead of copying the first action into state.
Verify that the anchor represents the recording's initial commanded pose.
Gripper state is reconstructed from button events; neither it nor yaw is a
measured physical pose. Gripper commands can take time to finish at deployment.
`--state-command-mode legacy` is only for reproducing old absolute datasets.

New training configs save `feature.history_padding: "first"`. Both the video
request planner and numeric sample loader repeat the first frame, preserving
chronological order near episode start. Deployment reads this setting from the
checkpoint. Old checkpoints without the field retain `current` padding.

The prepared configuration for the new run is
`src/policies/config/batch_20261002_10hz_chunk16_state20_lstm_seed0_causal.json`.
It uses a separate `fanuc85_batch_20261002_10hz_fw64_causal` dataset and a new
output directory, retaining the original architecture and optimization settings.
Recompute normalization statistics on this dataset and train from scratch;
do not resume the old checkpoint. To regenerate the dataset on another machine:

```bash
python /path/to/FANUC85_Control/processing/convert_fanuc_batch_to_robopolicy.py \
  /path/to/batch_20261002-143844 \
  --output-root /path/to/robopolicy/datasets/fanuc85_batch_20261002_10hz_fw64_causal \
  --task-slug fanuc85_batch_20261002_10hz_fw64_causal \
  --task 'fanuc haptic demonstration' \
  --hz 10 --time-base grid --state-match latest --video-match latest \
  --action-mode absolute --rotation-encoding quat --state-command-mode previous \
  --distance-threshold-m 0 --rotation-threshold-deg 0 --downsample-stride 1 \
  --force-window 64 --config-out /tmp/converter_generated_config.json
```

Use the prepared state20 training config above, not the converter's generic
config. On another machine, update its `dataset.data_dir` and `logging.out_dir`.
Both repos must be updated for automatic checkpoint padding negotiation.

---

## 2. Write a training config

Copy a current-generation config as the template — e.g.
`src/policies/config/msc_v3/a2_dist2mm_haptic.json`
(absolute actions + 2-step observation history + fixed center crop),
then edit these fields:

| Field | Meaning |
|---|---|
| `dataset.data_dir` | absolute path to `datasets/<slug>` |
| `dataset.task_filter.include_task_slugs` | `["<slug>"]` |
| `feature.features[]`: `images`/`state` → `history` | `1` = n_obs_steps 2 (current recipe). `0` = memoryless. **actions** stays `history: 0, future: 15` (chunk 16). |
| `model.crop_is_random` | `false` = deterministic center crop (best offline so far); `true` = random-crop augmentation |
| `model.use_state` | `false` for the state-blind (vision-only conditioning) ablation; default `true` |
| `model.use_force` | `true` only if the dataset has `force_window` and the config has the `force` feature |
| `train.num_steps` | 100000 is the usual budget (val error plateaus ~70–90k) |
| `train.eval_num_batches` | keep ≥8 — smaller makes val curves unreadably noisy |
| `logging.out_dir` | `runs/<group>/<run_name>` |

One config file = one training run. Keep a whole ablation set in one folder,
e.g. `src/policies/config/<group>/*.json`.

---

## 3. Train

### Single run

```bash
CUDA_VISIBLE_DEVICES=0 ~/miniconda3/envs/robopolicy/bin/python \
  scripts/policies/test_robot_flow_trainer_v2.py \
  --config src/policies/config/<group>/<run>.json
```

Resume after an interruption (needs a saved checkpoint, `save_every` steps):

```bash
... --config <same config> --resume latest
```

### Many runs: the GPU scheduler

```bash
~/miniconda3/envs/robopolicy/bin/python scripts/policies/run_ablation_force_training.py \
  --config-dir src/policies/config/<group> \
  --gpus 0,1 --per-gpu 2 \
  --first <run_a>,<run_b> \
  --watch
```

- Schedules every `*.json` in `--config-dir` over `gpus × per-gpu` slots,
  live progress + ETA per job.
- `--first name1,name2` (exact stems) runs those first, grabbing the lowest
  GPU slots in order.
- **Hot-reload**: drop a new config into the folder while it runs — it is
  picked up within ~1 min and queued. Configs whose dataset isn't converted
  yet wait automatically and start when the manifest appears.
- `--watch`: stay alive after the queue drains, keep watching the folder.
- `--resume`: pass `--resume latest` to every job (for restarting a killed set).
- Ctrl-C stops running jobs (they resume later with `--resume`).

### Outputs (per run, under `logging.out_dir`)

- `checkpoints/ckpt_step_*.pt`, `ckpt_final.pt`
- `run_config.resolved.json` — the exact resolved config (deploy needs this)
- `metrics.jsonl` / `metrics.csv`
- `loss_curves.png` — train/val flow loss (noisy; not the metric to judge by)
- `action_error_curves.png` — **val/mae_raw open-loop action error: the number
  to watch for convergence** (plateaus ≈ done)

---

## 4. After training

- **Evaluate offline (no robot)** — see [offline_eval.md](offline_eval.md):
  ```bash
  ~/miniconda3/envs/robopolicy/bin/python scripts/policies/offline_eval.py \
      --run runs/<group>/<run>
  ```
- **Package for another machine**: copy `ckpt_final.pt` +
  `run_config.resolved.json` per run into `packaged/<group>/<run>/`.
- **Deploy**: both repos on the `JGH` branch on the robot machine. Server:
  `scripts/policies/fanuc_policy_server.py --checkpoint ... --config <run_config.resolved.json>`.
  Client flags matching the current recipe:
  `--action-mode absolute --lock-yaw 40 --control-hz 5 --n-obs-steps 2 --stream-hz 30 --pipeline`.
