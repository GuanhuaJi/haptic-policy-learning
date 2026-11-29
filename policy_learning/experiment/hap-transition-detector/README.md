# Haptic vs Nonhaptic Phase Predictability

This experiment tests whether a small force-only causal network can identify the
current hex-key phase (`0 = insertion`, `1 = rotation`) more reliably in the
haptic dataset than in the nonhaptic dataset.

See [SUMMARY.md](SUMMARY.md) for the conclusion and key visual failure case.

The comparison uses the same protocol in both domains:

- the fixed 160/20/20 episode-level train/validation/test split from each release
- corrected Fx/Fy/Fz and force magnitude only (no time or episode progress)
- 10 Hz resampling
- a 2-second causal history window
- identical approximately 10k, 50k, and 100k-parameter MLP capacity sweeps
- five random seeds
- validation-only early stopping
- a fixed 0.5 decision threshold for every model and domain
- predicted transition time = first 10 Hz sample where `P(rotation) >= 0.5`

An elapsed-time-only logistic regression is reported as a control because phase
labels are monotonic within an episode. Balanced accuracy, ROC AUC, performance
within +/-3 seconds of the GT boundary, and transition-time error are
reported on held-out episodes.

Run from the repository root:

```bash
python3 experiment/hap-transition-detector/train_compare.py
python3 experiment/hap-transition-detector/reevaluate_fixed_threshold.py
python3 experiment/hap-transition-detector/plot_transition_error.py
python3 experiment/hap-transition-detector/evaluate_active_segment_crps.py
python3 experiment/hap-transition-detector/make_test_gallery.py
python3 experiment/hap-transition-detector/make_time_mae_gallery.py
python3 experiment/hap-transition-detector/make_result_videos.py
python3 experiment/hap-transition-detector/export_viewer_data.py
python3 experiment/hap-transition-detector/viewer_server.py --port 18766
```

`make_test_gallery.py` creates `results/test_gallery/index.html`. Every held-out
test episode is shown as one panel containing external-camera frames before,
at, and after the GT transition together with the 10k, 50k, and 100k
models' temporal rotation probabilities. Each plot uses the five-seed ensemble
mean and shows its per-seed range.

`make_result_videos.py` creates `results/test_videos/index.html` and 40 H.264 MP4s.
Each MP4 places the external-camera video above a causal probability graph for
all three model capacities. During playback, only probabilities available up to
the current frame are revealed; the current values are also burned into every
frame.

Use `--help` to override dataset roots, seeds, epochs, or output location.

The defaults use the locally built `HexkeyHapticAnnotated200` and
`HexkeyNonhapticAnnotated200` release directories. On another machine, extract
those datasets and pass their roots with `--haptic-root` and
`--nonhaptic-root`. FFmpeg must be available on `PATH` to generate video frames.

## Outputs

- `results/REPORT.md`: metric table and conclusion
- `results/results.json`: complete per-seed and per-episode metrics
- `results/comparison_metrics.png`: 10k/50k/100k capacity comparison
- `results/transition_mae_by_capacity.png`: GT transition-time MAE by domain and capacity
- `results/ACTIVE_SEGMENT_CRPS.md`: definitions of active-normalized CRPS and fixed-threshold Time MAE
- `results/active_segment_crps_results.json`: force-active boundaries and per-seed/per-episode normalized scores
- `results/active_normalized_crps_by_capacity.png`: active-normalized CRPS by domain and model capacity
- `results/example_predictions.png`: representative probability timelines
- `results/test_gallery/index.html`: all 40 held-out active-normalized CRPS panels
- `results/time_mae_gallery/index.html`: all 40 held-out fixed-threshold Time MAE panels
- `results/test_videos/index.html`: all 40 held-out test result MP4s
- `results/test_videos/*.mp4`: 480x450 H.264 videos at 10 fps
- `results/viewer_data/`: compact 10 Hz probability timelines for the realtime viewer
- `results/*.pt`: model checkpoints, including normalization and training metadata

## Realtime test viewer

Open [http://localhost:18766](http://localhost:18766) after starting
`viewer_server.py`. The viewer exposes only the 20 haptic and 20 nonhaptic
held-out test episodes. The upper panel streams the external-camera video; the
lower panel reveals the model-head rotation probability causally during
playback. Playing, pausing, seeking, and clicking the graph keep the video and
probability playhead synchronized.

## Environment

```bash
python3 -m pip install -r experiment/hap-transition-detector/requirements.txt
```
