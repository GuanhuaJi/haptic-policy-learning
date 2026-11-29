# RoboPolicy

Flow-matching policy learning for robot manipulation (CG-L2 benchmark).  
Policy code lives under `src/policies/`; runnable entrypoints under `scripts/policies/`.  
Simulation environments and evaluation live under `repos/robot_envs/`.

---

## Table of contents

1. [Setup](#1-setup)
2. [Project map](#2-project-map)
3. [Data pipeline](#3-data-pipeline)
4. [Training](#4-training)
5. [Whiteboard extraction and line scoring](#5-whiteboard-extraction-and-line-scoring)
6. [Related docs](#6-related-docs)

---

## 1. Setup

Install [uv](https://github.com/astral-sh/uv) (fast Python package manager):

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Create the virtual environment and install all dependencies including PyTorch:

```bash
cd robopolicy
uv sync --python 3.10 --all-extras
source .venv/bin/activate
```

> `--all-extras` is required to pull in the `torch` extras group used by training.

Verify CUDA is available:

```bash
python -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available())"
```

---

## 2. Project map

```
src/policies/
  config/           # JSON run configs (model, data, training, logging)
  datasets/         # RobotDatasetV2, FeatureConfig, RobotProcessor
  policies/         # Network architectures (FlowMatchingEnvStateAttentionNetwork, …)
  tools/            # HDF5 → small-files converter
  training/         # Trainer, evaluator, policy loading API

scripts/policies/
  test_robot_flow_trainer_v2.py       # image-conditioned training entrypoint
  test_robot_flow_trainer_v2_state.py # state-only training entrypoint
  convert_hdf5_to_small_files.py      # data conversion wrapper
  test_robot_dataset.py               # dataloader throughput check
  test_dataset_coverage.py            # coverage / balance check

```

---

## 3. Data pipeline

### 3.1 Dataset format

The processed dataset uses a small-files layout:

```
<dataset_root>/
  dataset_manifest.json        # top-level manifest listing all task slugs
  normalization_stats.npz      # cached per-feature stats (min/max/mean/std) for normalization
                               # (task-filtered runs may create `normalization_stats__tasks_<hash>.npz`)
  <task_slug>/                 # one sub-directory per task (e.g. "state")
    demo_manifest.json         # per-task metadata (task name, source file, Hz)
    shards/
      shard_000.hdf5           # each shard holds N demos (default 10–25)
      shard_001.hdf5
      …
    videos_shards/             # (optional) per-shard MP4s for image modalities
      shard_000.mp4
      …
```

Standard observation keys inside each shard demo:

| Key | Shape | Description |
|---|---|---|
| `obs/robot0_eef_pos` | `(T, 3)` | End-effector position (world frame) |
| `obs/robot0_eef_quat` | `(T, 4)` | End-effector quaternion (xyzw, world frame) |
| `obs/robot0_gripper_qpos` | `(T, 2)` | Gripper finger joint positions |
| `obs/object` | `(T, 42)` | All 6 entity poses (3 objects + 3 containers) concatenated in world frame, each 7-D (pos + quat) |
| `obs/object_rel_eef` | `(T, 42)` | Same poses expressed in EEF frame — computed automatically by the converter |
| `actions` | `(T, 7)` | OSC delta actions (Δpos, Δrot, gripper) |

`obs/object_rel_eef` is optional.

### 3.2 Download the example dataset

The raw RoboMimic HDF5 demos are hosted on Hugging Face (`EDGE-qy/CG`).
Download one file (edit the script to uncomment more):

```bash
python scripts/policies/download_dataset_from_huggingface.py \
  --save_dir /mnt/ssd/yixiao/cg
```

`--save_dir` sets the output directory (default: `downloaded_datasets`).  
The script downloads `demo_00_highres.hdf5` by default; edit the `filenames`
list in the script to pull additional files (`demo_01`, `demo_10`, …, `demo_22`).
Each file name encodes the task: the first digit is the object index
(0=cross, 1=cube, 2=cylinder) and the second is the container index
(0=bin, 1=cup, 2=plate).

### 3.3 Convert HDF5 → small-files dataset

```bash
python scripts/policies/convert_hdf5_to_small_files.py \
  --input_dir  /mnt/ssd/yixiao/cg \
  --output_root /mnt/ssd/yixiao/cg/datasetv2/processed_all \
  --no_images \
  --demos_per_shard 10 \
  --overwrite \
  --mix_tasks \
  --mixed_task_slug state
```

> The CLI wrapper lives in `scripts/`; the implementation is in
> `src/policies/tools/convert_hdf5_to_small_files.py`.

**All arguments:**


| Argument                    | Default           | Description                                                                                                                                                           |
| --------------------------- | ----------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `--input_dir`               | *(required)*      | Directory containing source `*.hdf5` files (RoboMimic format).                                                                                                        |
| `--output_root`             | *(required)*      | Output root; writes to `<output_root>/<task_slug>/`.                                                                                                                  |
| `--files`                   | all `*.hdf5`      | Comma-separated list of specific files to convert.                                                                                                                    |
| `--demos_per_shard`         | 25                | Number of demos packed into each output shard HDF5. Lower values (e.g. 10) make random-access cheaper at the cost of more files.                                      |
| `--timestamps_hz`           | 50.0              | Hz used to synthesize timestamps when the source HDF5 has none.                                                                                                       |
| `--no_images`               | off               | Skip all image/video modalities — no MP4s are written and `images` is removed from manifests. Use this for state-only training to save disk and conversion time.      |
| `--video_fps`               | = `timestamps_hz` | FPS for encoded MP4s.                                                                                                                                                 |
| `--video_read_chunk_frames` | 64                | Frames read per chunk from source HDF5 during encoding (throughput only).                                                                                             |
| `--hdf5_compression`        | `gzip`            | Compression codec for numeric shard datasets (`gzip`, `lzf`, or `None`).                                                                                              |
| `--hdf5_compression_level`  | 4                 | Gzip compression level (1–9).                                                                                                                                         |
| `--overwrite`               | off               | Overwrite an existing output dataset instead of raising an error.                                                                                                     |
| `--mix_tasks`               | off               | Merge demos from all input files into a single mixed dataset, shuffled across shards. Reduces task imbalance within each shard — recommended for multi-task training. |
| `--mixed_task_slug`         | `mixed`           | Folder name used when `--mix_tasks` is enabled.                                                                                                                       |
| `--mix_seed`                | 0                 | RNG seed for mixing demos across tasks.                                                                                                                               |


### 3.4 Validate the dataloader

```bash
python scripts/policies/test_robot_dataset.py \
  --config src/policies/config/default_run_config_state_only_ac20_k8.json
```

Runs a throughput test of the dataloader (samples/s, batch latency) using the
`dataset` and `feature` sections of the given config.

---

## 4. Training

### 4.1 State-only policy (recommended)

The state policy takes `robot_state` (EEF pos + quat + gripper, 9-D) and
`env_state` (object/container poses, 45-D) as input — no images required.
It is faster to train and easier to deploy than the image-conditioned variant.

```bash
python scripts/policies/test_robot_flow_trainer_v2_state.py \
  --config src/policies/config/default_run_config_state_only_ac20_k8.json
```

### 4.2 State policy with runtime relative-pose conversion

Uses raw HDF5 demos (with `obs/object` in world frame) and converts object
poses to EEF-relative coordinates on the fly inside the dataloader.
Functionally equivalent to `state_only` but avoids needing pre-converted data.

```bash
python scripts/policies/test_robot_flow_trainer_v2_state.py \
  --config src/policies/config/default_run_config_state_convert_in_robot_dataset.json
```

### 4.3 Direct-select ("expert") policy

Instead of using task-conditioned attention pooling, the policy directly
indexes the target object and container tokens by their task IDs.  Network
input is `robot_state + target_obj_pose + target_cont_pose`.  This is the
simplest possible conditioning — effectively an oracle/expert policy since
it explicitly selects the relevant entities.

```bash
python scripts/policies/test_robot_flow_trainer_v2_state.py \
  --config src/policies/config/default_run_config_state_direct_select_ac20_k8.json
```

### 4.4 Image-conditioned policy

Uses DiNO-based visual features in addition to robot state.  Requires a
dataset with MP4 video modalities (convert without `--no_images`).

```bash
source .venv/bin/activate

python scripts/policies/test_robot_flow_trainer_v2.py \
  --config src/policies/config/default_run_config_key_ac20_k8.json
```


---

### 4.5 Run config reference

All training is driven by a single JSON config file. Below is a full field-by-field reference.

#### `feature.features[]` — what the dataset loads

Each entry defines one named feature:


| Field         | Description                                                                                                                                                                                                                 |
| ------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `key`         | Feature name used internally: `"actions"`, `"state"`, `"env_state"`, `"images"`.                                                                                                                                            |
| `shape`       | Expected shape per timestep, e.g. `[7]` for 7-D actions.                                                                                                                                                                    |
| `source_type` | `"hdf5"` (numeric array) or `"video"` (camera frames).                                                                                                                                                                      |
| `paths`       | HDF5 keys to concatenate, e.g. `["obs/robot0_eef_pos", "obs/robot0_eef_quat", "obs/robot0_gripper_qpos"]`. Setting `paths: ["obs/object"]` for `env_state` triggers **runtime relative-pose conversion** in the dataloader. |
| `history`     | Extra past steps to include (0 = current step only).                                                                                                                                                                        |
| `future`      | Extra future steps (used for action chunks): `future: 15` loads a 16-step action window.                                                                                                                                    |


#### `dataset` — data loading


| Field                           | Default      | Description                                                                                                        |
| ------------------------------- | ------------ | ------------------------------------------------------------------------------------------------------------------ |
| `data_dir`                      | *(required)* | Path to the processed small-files dataset root.                                                                    |
| `cameras`                       | `[]`         | Camera names to load (empty = no images).                                                                          |
| `task_filter.include_task_slugs` | `[]`        | If set, only include these task slugs (subfolder names under `data_dir`).                                          |
| `task_filter.exclude_task_slugs` | `[]`        | If set, exclude these task slugs.                                                                                  |
| `split.val_fraction`            | 0.01         | Fraction of demos held out for validation.                                                                         |
| `split.split_seed`              | 0            | Seed for the train/val split.                                                                                      |
| `sampling.k_passes`             | 8            | How many passes over the dataset per "epoch" equivalent. Higher values increase diversity at the cost of more I/O. |
| `sampling.active_window_shards` | 20           | Number of shards kept open simultaneously. More = more diversity; less = less memory.                              |
| `sampling.locality_block_size`  | 64           | Contiguous samples drawn from one shard before switching. Improves sequential I/O.                                 |
| `loader.batch_size`             | 128          | Training batch size.                                                                                               |
| `loader.num_workers`            | 16           | DataLoader worker processes.                                                                                       |


#### `processor` — normalization


| Field                | Description                                                                                           |
| -------------------- | ----------------------------------------------------------------------------------------------------- |
| `normalization_type` | `"zscore"` (standardize with mean/std) or `"minmax"` (scale using min/max).                           |
| `normalize_actions`  | Normalize action targets during training and denormalize during inference.                            |
| `normalize_states`   | Normalize `state` and `env_state` inputs.                                                             |
| `stats_cache_path`   | Optional path for the cached normalization `.npz` file. If empty and task filtering is enabled, a task-specific cache file is used. |
| `add_task_indices`   | Extract `(object_idx, container_idx)` from the demo task string and add them as conditioning signals. |
| `obj_to_idx`         | Mapping from object name → integer index, e.g. `{"cross": 0, "cube": 1, "cylinder": 2}`.              |
| `container_to_idx`   | Mapping from container name → integer index, e.g. `{"bin": 0, "cup": 1, "plate": 2}`.                 |

When multiple names overlap (e.g. `"mug"` vs `"mug with no handle"`), task-index extraction prefers the most specific match (longest phrase) with word-boundary matching.


#### `model` — network architecture


| Field                                                      | Description                                                                                                                                                             |
| ---------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `policy_head_type`                                         | Policy head type: `"conv"` (FiLMConvPolicyHead, 1D UNet) or `"transformer"` (DiT-style AdaLN Transformer action decoder).                                                |
| `env_state_mode`                                           | `"attention_pool"` (default): task-conditioned attention over entity tokens. `"direct_select"`: directly index target object/container by task ID — simpler and faster. |
| `pooled_dim`                                               | Output dim of the query-pooled token features produced by the fusion module (used for env-state attention pooling and image token pooling).                              |
| `num_query_tokens`                                         | Number of learnable query tokens (2 = one for object, one for container). Used by query-based pooling (image/env attention) and by transformer `concat_tokens` context. |
| `fusion_type`                                              | `"cross"` or `"self"` fusion/pooling over token sequences using external query tokens (used in image policies and env-state attention policies).                         |
| `fusion_num_layers` / `fusion_num_heads` / `fusion_ff_dim` | Transformer parameters for the fusion module (attention pooling).                                                                                                       |
| `fusion_dropout`                                           | Dropout used inside the fusion module.                                                                                                                                  |
| `fusion_mask_type`                                         | Query mask mode for cross-attn pooling (e.g. `"none"`, `"query_separate"`). Ignored by self-attn pooling.                                                                |
| `camera_feature_combine`                                   | How to combine per-camera features: `"concat"` or `"mean"`.                                                                                                              |
| `down_dims`                                                | Hidden dimensions of the flow-matching conv UNet head: `[128, 256, 512]` (only used when `policy_head_type="conv"`).                                                     |
| `vision_model_size`                                        | DINOv2 backbone size: `"small"`, `"base"`, etc. (image-conditioned only).                                                                                               |
| `freeze_vision_backbone`                                   | If `true`, DINOv2 weights are frozen during training (image-conditioned only).                                                                                          |
| `transformer_context_mode`                                 | When `policy_head_type="transformer"`: `"fused_queries"` (pool patch tokens into a small query set using fusion) or `"concat_tokens"` (concat query+patch tokens).      |
| `transformer_context_dim`                                  | When `transformer_context_mode="concat_tokens"`: projection dim for concatenated `(query + patch)` tokens before feeding to the action decoder.                          |
| `transformer_d_model`                                      | Transformer action decoder width (token embedding dim).                                                                                                                  |
| `transformer_n_layers`                                     | Number of transformer blocks in the action decoder.                                                                                                                      |
| `transformer_n_heads`                                      | Number of attention heads in the action decoder.                                                                                                                         |
| `transformer_ff_dim`                                       | Feed-forward hidden dim in the action decoder (typically 4×d_model).                                                                                                     |
| `transformer_time_embed_dim`                               | Timestep/state embedding size used by AdaLN conditioning in the action decoder.                                                                                          |
| `transformer_dropout`                                      | Residual/MLP dropout in the action decoder.                                                                                                                              |
| `transformer_attention_dropout`                            | Attention dropout in the action decoder.                                                                                                                                 |


#### `algo` — flow-matching


| Field                 | Description                                                                                  |
| --------------------- | -------------------------------------------------------------------------------------------- |
| `path_type`           | `"linear"`: straight-line interpolation between noise and data (standard rectified flow).    |
| `scheduler_type`      | `"uniform"`: sample timesteps uniformly in [0, 1] during training.                           |
| `num_inference_steps` | Number of Euler integration steps at inference time. Lower = faster; 10 is a good trade-off. |
| `guidance_scale`      | Classifier-free guidance scale (1.0 = no guidance).                                          |
| `ot_reg`              | Optimal-transport regularisation weight (reduces transport cost).                            |


#### `train` — optimizer and schedule


| Field                      | Description                                                                                  |
| -------------------------- | -------------------------------------------------------------------------------------------- |
| `lr`                       | Peak learning rate (AdamW).                                                                  |
| `weight_decay`             | AdamW weight decay.                                                                          |
| `amp`                      | Enable `torch.cuda.amp` mixed-precision training. Faster but uses FP16 for forward/backward. |
| `grad_clip_norm`           | Gradient clipping by global norm.                                                            |
| `num_steps`                | Total training steps.                                                                        |
| `eval_every`               | Run validation every N steps.                                                                |
| `save_every`               | Save a checkpoint every N steps.                                                             |
| `lr_schedule.type`         | `"cosine"` warmup + cosine decay.                                                            |
| `lr_schedule.warmup_steps` | Number of linear warmup steps.                                                               |


#### `logging`


| Field                                   | Description                                                       |
| --------------------------------------- | ----------------------------------------------------------------- |
| `out_dir`                               | Local directory for checkpoints and logs (relative to repo root). |
| `wandb.enabled`                         | Enable Weights & Biases logging.                                  |
| `wandb.project` / `entity` / `run_name` | W&B project, team, and run name.                                  |


### 4.6 Available configs


| Config file                                              | Mode                   | Notes                                                          |
| -------------------------------------------------------- | ---------------------- | -------------------------------------------------------------- |
| `default_run_config_state_only_ac20_k8.json`             | State + attention-pool | Reads `obs/object_rel_eef` (pre-converted EEF-relative poses)  |
| `default_run_config_state_convert_in_robot_dataset.json` | State + attention-pool | Reads raw `obs/object` and converts to EEF-relative on the fly |
| `default_run_config_state_direct_select_ac20_k8.json`    | State + direct-select  | Simplest conditioning; effectively an expert policy            |
| `default_run_config_key_ac20_k8.json`                    | Image + state          | DINOv2 visual backbone; needs video data                       |
| `default_run_config_key_ac20_k8_amp.json`                | Image + state          | Same but with `amp: true`                                      |
| `l4_1s_transformer_cross.json`                           | Image + transformer     | Transformer head, `transformer_context_mode="fused_queries"`, fusion=`"cross"` |
| `l4_1s_transformer_self.json`                            | Image + transformer     | Transformer head, `transformer_context_mode="fused_queries"`, fusion=`"self"`  |
| `l4_1s_transformer_concat.json`                          | Image + transformer     | Transformer head, `transformer_context_mode="concat_tokens"` (no fusion pooling) |


---

## 5. Whiteboard extraction and line scoring

`scripts/extract_whiteboard.py` processes photos of the fixed whiteboard setup.
It can:

1. Detect the whiteboard quadrilateral in each photo.
2. Perspective-correct the photo so only the whiteboard plane is shown.
3. Extract dark marker strokes from the corrected whiteboard.
4. Overlay detected strokes in red.
5. Score each line for stroke-width consistency and continuity.

The script assumes the same whiteboard and similar lighting, but the camera
perspective may change between photos. By default it auto-detects the board
corners from edge/Hough-line candidates. Manual corners are still supported as a
fallback.

### 5.1 Dependencies

The script uses OpenCV, NumPy, and scikit-image:

```bash
python -m pip install opencv-python numpy scikit-image
```

`scikit-image` is used for `skeletonize`; OpenCV is used for edge detection,
perspective correction, morphology, connected components, and distance
transform.

### 5.2 Basic usage

Process one image and write the perspective-corrected whiteboard:

```bash
python scripts/extract_whiteboard.py \
  "/path/to/input.jpg" \
  /path/to/whiteboard_extracted.jpg
```

Generate all debug and analysis artifacts:

```bash
python scripts/extract_whiteboard.py \
  "/path/to/input.jpg" \
  /path/to/whiteboard_extracted.jpg \
  --debug /path/to/whiteboard_debug_overlay.jpg \
  --line-overlay /path/to/whiteboard_lines_overlay.jpg \
  --line-mask /path/to/whiteboard_lines_mask.png \
  --line-scores /path/to/whiteboard_line_scores.json \
  --expected-lines 4
```

Useful outputs:

| Output | Description |
|---|---|
| `output` positional path | Perspective-corrected whiteboard image |
| `--debug` | Original image with the detected whiteboard quadrilateral drawn in red |
| `--line-overlay` | Corrected whiteboard with detected marker strokes overlaid in red |
| `--line-mask` | Binary mask of detected marker strokes |
| `--line-scores` | JSON containing continuity and stroke-width scores |

If a specific image needs manual corner correction, pass four corners in
top-left, top-right, bottom-right, bottom-left order:

```bash
python scripts/extract_whiteboard.py \
  "/path/to/input.jpg" \
  /path/to/whiteboard_extracted.jpg \
  --corners "139,198:832,253:824,1002:237,1171"
```

### 5.3 Algorithm

Whiteboard detection:

- Run Canny edge detection on the input image.
- Use probabilistic Hough lines to find long edge candidates.
- Split candidates into likely top, bottom, left, and right board edges by
  angle and image position.
- Try edge combinations, compute their four intersections, and reject invalid
  quadrilaterals by area, convexity, and aspect ratio.
- Score remaining candidates by how white and low-saturation the warped
  interior looks, while penalizing very dark regions and implausible aspect
  ratios.
- Warp the best quadrilateral with `cv2.getPerspectiveTransform` and
  `cv2.warpPerspective`.

Line extraction:

- Threshold dark pixels on the corrected whiteboard.
- Ignore calibrated margins so frame shadows are not treated as marker strokes.
- Use morphology to remove small noise.
- Use horizontal closing to group short broken stroke segments into one line.
- Use connected components to identify each line group.
- Keep the original dark pixels near each grouped component for the final mask,
  so artificial bridge pixels are not drawn as real strokes.

Line scoring:

- `width_consistency` uses `skimage.morphology.skeletonize` to get the stroke
  centerline.
- `cv2.distanceTransform` measures distance from each skeleton point to the
  stroke boundary.
- Local stroke width is estimated as `2 * distance`.
- The width score is based on coefficient of variation:
  `std_width / mean_width`; lower variation gives a higher score.
- `continuity_score` counts how many raw connected stroke parts exist inside a
  grouped line. If a line has `N` raw parts, it has `N - 1` gaps.
- `combined_score` currently weights width consistency at 65% and continuity at
  35%.

### 5.4 Score JSON fields

`--line-scores` writes JSON with two groups:

| Field | Description |
|---|---|
| `all_line_scores` | Scores for every detected line, including broken lines |
| `scores` | Backward-compatible list of only unbroken lines |

Important per-line fields:

| Field | Description |
|---|---|
| `line_index_top_to_bottom` | 1-based line order after sorting by vertical position |
| `box` | Bounding box `[x, y, width, height]` in corrected-whiteboard pixels |
| `raw_parts` | Number of original connected stroke components in this line group |
| `is_broken` | `true` when `raw_parts > 1` |
| `gap_count` | Number of detected gaps; equal to `raw_parts - 1` |
| `gap_widths_px` | Horizontal widths of each gap in pixels |
| `total_gap_width_px` | Sum of gap widths |
| `continuity_score` | Higher means fewer/smaller gaps |
| `width_consistency.score` | Higher means more consistent marker thickness |
| `width_consistency.mean_width_px` | Mean estimated stroke width in pixels |
| `width_consistency.std_width_px` | Standard deviation of estimated stroke width |
| `width_consistency.coefficient_of_variation` | `std_width_px / mean_width_px` |
| `combined_score` | Weighted score combining width and continuity |

Example result for a broken line:

```json
{
  "line_index_top_to_bottom": 1,
  "raw_parts": 7,
  "is_broken": true,
  "gap_count": 6,
  "gap_widths_px": [5, 12, 23, 17, 18, 6],
  "continuity_score": 83.33,
  "width_consistency": {
    "score": 73.94,
    "mean_width_px": 11.0,
    "std_width_px": 1.29,
    "coefficient_of_variation": 0.1173
  },
  "combined_score": 77.23
}
```

### 5.5 Tested examples

The script was tested on:

```bash
/Users/jiguanhua/Downloads/微信图片_20260610205143_176_12.jpg
/Users/jiguanhua/Downloads/微信图片_20260610213040_177_12.jpg
```

Example commands used during testing:

```bash
python scripts/extract_whiteboard.py \
  "/Users/jiguanhua/Downloads/微信图片_20260610205143_176_12.jpg" \
  /Users/jiguanhua/robopolicy/whiteboard_extracted_auto_205143.jpg \
  --debug /Users/jiguanhua/robopolicy/whiteboard_debug_overlay_auto_205143.jpg \
  --line-overlay /Users/jiguanhua/robopolicy/whiteboard_lines_overlay_auto_205143.jpg \
  --line-mask /Users/jiguanhua/robopolicy/whiteboard_lines_mask_auto_205143.png \
  --line-scores /Users/jiguanhua/robopolicy/whiteboard_line_scores_auto_205143.json \
  --expected-lines 3

python scripts/extract_whiteboard.py \
  "/Users/jiguanhua/Downloads/微信图片_20260610213040_177_12.jpg" \
  /Users/jiguanhua/robopolicy/whiteboard_extracted_auto_213040.jpg \
  --debug /Users/jiguanhua/robopolicy/whiteboard_debug_overlay_auto_213040.jpg \
  --line-overlay /Users/jiguanhua/robopolicy/whiteboard_lines_overlay_auto_213040.jpg \
  --line-mask /Users/jiguanhua/robopolicy/whiteboard_lines_mask_auto_213040.png \
  --line-scores /Users/jiguanhua/robopolicy/whiteboard_line_scores_auto_213040.json \
  --expected-lines 4
```

---

## 6. Related docs


| Document                                     | What it covers                                                            |
| -------------------------------------------- | ------------------------------------------------------------------------- |
| `src/policies/datasets/README.md`            | Detailed small-files dataset format, `FeatureConfig`, sampling parameters |
| `scripts/policies/README.md`                 | Training script usage and output artifacts                                |
| `src/policies/training/README_deployment.md` | Inference API: `load_robot_flow_policy`, input tensor contract            |
