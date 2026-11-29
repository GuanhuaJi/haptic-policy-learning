# Dataset Recorder

Standalone RealSense episode recorder for training data collection.

This recorder is intentionally separate from the haptic control GUI. It records
the two camera streams and sends local start/stop episode commands to the
haptic GUI:

- `D405` as `wrist`
- `D435` as `external`

## Environment

The dedicated conda environment is:

```powershell
conda activate hrl-recorder
```

Installed packages:

```text
pyrealsense2
opencv-python
numpy
```

To recreate the environment later:

```powershell
conda env create -f .\3-dataset-recorder\environment.yml
```

## Run

For linked camera + haptic/robot collection, start the haptic GUI first:

```powershell
.\1-sender-app-haptic-dev\gui-app\run-gui-app.ps1
```

The GUI should print:

```text
DatasetControlReceiver: listening on 127.0.0.1:9100
```

Then start the recorder from the repository root:

```powershell
.\3-dataset-recorder\run-recorder.ps1
```

Or directly:

```powershell
conda run -n hrl-recorder python .\3-dataset-recorder\record_episode.py
```

The recorder sends haptic GUI control packets to:

```text
127.0.0.1:9100
```

## Controls

```text
s  start episode recording
e  end episode recording
q  quit
```

## Output

Each completed episode is saved under:

```text
3-dataset-recorder/dataset/episode_YYYYMMDD-HHMMSS/
```

Files:

```text
metadata.json
events.csv
external.mp4
external_frames.csv
wrist.mp4
wrist_frames.csv
robot_haptic.csv
force_haptic.csv
haptic_events.csv
```

Frame timestamp CSV columns:

```text
frame_index,t_capture_wall_ns,t_capture_perf_ns,rs_timestamp_ms
```

The `robot_haptic.csv`, `force_haptic.csv`, and `haptic_events.csv` files are
written by the haptic GUI after it receives the recorder's start command.

Both camera frame CSVs and haptic/robot CSVs include wall-clock nanosecond
timestamps. Use `t_capture_wall_ns` from the camera frame CSVs and `t_wall_ns`
from the haptic/robot CSVs for offline alignment.
