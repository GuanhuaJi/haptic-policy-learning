# External crop Web UI

Start the selector:

```bash
PYTHONPATH=src .venv/bin/python tools/external_crop_webui/server.py \
  --host 0.0.0.0 --port 7860
```

Open port 7860, choose an episode and time, then drag a square ROI. The saved
source-space coordinates are written to:

```text
experiment/hexkey_mix/external_crop_selection.json
```

`queue_state60_30hz_selected_crop.sh` waits for this file, locks the selection,
rebuilds every external-camera frame while preserving all other dataset bytes,
and starts the paired LSTM ~1K/~10K runs on GPUs 2 and 3.
