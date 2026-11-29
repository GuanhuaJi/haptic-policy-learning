# Force Phase Annotation UI

A local web UI for labeling the insertion-to-rotation transition in hex-key robot episodes. It displays corrected force signals and a synchronized external-camera video for each episode.

Each sample receives one of two labels:

- Samples before the boundary: class `0` (`insertion`)
- The boundary sample and all later samples: class `1` (`rotation`)

The original batch data and videos are never modified.

## Requirements

- Python 3.10+
- NumPy
- FFmpeg with `libx264`
- A batch directory containing `batch_metadata.json` and `episode_*/robot_control.csv`, `external.mp4`, and `external_frames.csv`

## Quick start

Run from the repository root:

```bash
python3 experiment/annotation_force/server.py \
  --host 127.0.0.1 \
  --port 18765 \
  --no-auth
```

Open [http://localhost:18765](http://localhost:18765) in a browser.

By default, the tool loads:

- `batch_20260812-172247`
- `batch_20260812-221913`

Pass `--batch` multiple times to use different batches:

```bash
python3 experiment/annotation_force/server.py \
  --host 127.0.0.1 \
  --port 18765 \
  --no-auth \
  --batch /path/to/batch_a \
  --batch /path/to/batch_b
```

## Annotation workflow

1. Select a batch tab.
2. Filter or sort the episode list by outcome, review state, or confidence.
3. Select an episode.
4. Move the boundary by clicking the force graph, dragging the slider, editing the boundary position, or pressing the left/right arrow keys.
5. Check the synchronized video frame.
6. Click **Save and Next**.

The graph uses:

- corrected Fx
- corrected Fy
- corrected Fz
- force magnitude

Useful shortcuts:

- `S`: save and open the next visible episode
- `N`: open the next visible episode
- `P`: open the previous visible episode
- Left/right arrows: move the boundary by one sample

Saving an automatic proposal marks it as manually reviewed, even when the boundary was not changed.

## Video synchronization and caching

The external-camera video is shown to the right of the force graph.

- Moving the boundary seeks the video to the corresponding frame.
- Playing or scrubbing the video moves the graph boundary and slider in real time.
- **Set boundary to current frame** explicitly copies the current video time to the boundary.

Source videos use mp4v, so the server creates browser-compatible H.264 proxies without changing the originals. Conversion uses x264 CPU SIMD (including AVX/AVX2 when supported), multiple threads, 480x360 output, and one-second keyframe intervals for responsive seeking.

Converted videos are stored in:

```text
experiment/annotation_force/.video_cache/h264_480p_v2/
```

The cache persists across server restarts and is ignored by Git. Once the current video becomes playable, the next episode in the active filter/sort order is converted in the background.

## Automatic hex-key proposals

Generate proposals for every episode that does not already have an annotation:

```bash
python3 experiment/annotation_force/auto_annotate.py
```

Preview proposals without writing files:

```bash
python3 experiment/annotation_force/auto_annotate.py --dry-run
```

The detector looks for a sustained 40 mm insertion-depth change followed by continued yaw rotation. Existing manual annotations are preserved. Automatic proposals are marked `needs_review` and include a confidence score and detector details.

To regenerate only existing automatic proposals while preserving manual reviews:

```bash
python3 experiment/annotation_force/auto_annotate.py --overwrite-auto
```

## Output files

Annotation JSON:

```text
experiment/annotation_force/annotations/<batch_id>/<episode_id>.json
```

Model-ready NumPy data:

```text
experiment/annotation_force/model_data/<batch_id>/<episode_id>.npz
```

Dataset manifest:

```text
experiment/annotation_force/model_data/manifest.json
```

The annotation JSON stores the boundary position, source CSV row, timestamp, class intervals, review status, provenance, and automatic-detector metadata.

Each NPZ contains:

- `features`: float32 `[N, 4]` — corrected Fx, Fy, Fz, and force magnitude
- `labels`: int64 `[N]` — insertion=`0`, rotation=`1`
- `corrected_force`: float32 `[N, 3]`
- `raw_force`: float32 `[N, 3]`
- `force_magnitude`: float32 `[N]`
- `time_sec`: float64 `[N]`
- `row_index`: int64 `[N]`
- `feature_names` and `class_names`

Load an episode directly into PyTorch:

```python
import numpy as np
import torch

path = "experiment/annotation_force/model_data/<batch>/<episode>.npz"
with np.load(path, allow_pickle=False) as data:
    x = torch.from_numpy(data["features"])  # [N, 4], float32
    y = torch.from_numpy(data["labels"])    # [N], int64
```

## Remote access and authentication

Binding to `127.0.0.1` does not require authentication. When binding to a non-loopback address, the server generates a random Basic-auth password and prints it at startup. The username is `annotator`.

Specify a fixed password with:

```bash
python3 experiment/annotation_force/server.py \
  --host 0.0.0.0 \
  --port 18765 \
  --access-token YOUR_PASSWORD
```

Use `--no-auth` on a non-loopback address only in a trusted, isolated environment.
