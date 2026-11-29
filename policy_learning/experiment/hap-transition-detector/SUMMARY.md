# Haptic vs Nonhaptic Transition Detector

## Question

Can a small force-only network detect the manually annotated GT insertion-to-rotation
transition, and is that transition more identifiable in haptic data than in
nonhaptic data?

## Protocol

- 200 haptic and 200 nonhaptic successful episodes
- separate episode-level 8:1:1 splits for each domain: 160 train / 20 validation / 20 test
- inputs: corrected Fx/Fy/Fz and force magnitude only
- no time, episode progress, pose, command, video, or future force as model inputs
- 10 Hz resampling with a causal 2-second force window
- approximately 10k, 50k, and 100k trainable parameters
- five seeds per domain and capacity; 30 trained models total
- validation-only early stopping
- fixed decision threshold of 0.5 for every model and domain
- predicted transition = first 10 Hz sample where `P(rotation) >= 0.5`

## Held-out test results

| Domain | Parameters | Balanced accuracy | BA within +/-3 s | ROC AUC | Transition MAE |
|---|---:|---:|---:|---:|---:|
| Haptic | 10,031 | 0.985 +/- 0.000 | 0.947 +/- 0.001 | 0.999 +/- 0.000 | 0.79 +/- 0.58 s |
| Haptic | 49,891 | 0.984 +/- 0.002 | 0.944 +/- 0.007 | 0.999 +/- 0.000 | 0.71 +/- 0.49 s |
| Haptic | 99,813 | 0.984 +/- 0.003 | 0.946 +/- 0.007 | 0.999 +/- 0.000 | 0.90 +/- 0.59 s |
| Nonhaptic | 10,031 | 0.948 +/- 0.002 | 0.894 +/- 0.016 | 0.984 +/- 0.001 | 2.87 +/- 0.23 s |
| Nonhaptic | 49,891 | 0.953 +/- 0.002 | 0.901 +/- 0.008 | 0.986 +/- 0.001 | 2.79 +/- 0.19 s |
| Nonhaptic | 99,813 | 0.953 +/- 0.001 | 0.907 +/- 0.009 | 0.986 +/- 0.001 | 3.16 +/- 0.38 s |

![Transition-time MAE by model capacity](results/transition_mae_by_capacity.png)

The 100k five-seed probability ensemble gives another episode-level view:

- Haptic: 0.26 s mean absolute transition error, 0.15 s median, 0/20 over 1 s
- Nonhaptic: 2.94 s mean, 0.68 s median, 9/20 over 1 s, worst error 12.54 s

## Conclusion

The result supports the weaker form of the hypothesis: haptic force history has
a substantially sharper and more reliable insertion-to-rotation signal. This
advantage persists from 10k through 100k parameters, so it is not caused by an
undersized nonhaptic model.

The strong form—"nonhaptic has no useful explanatory signal"—is not supported.
Nonhaptic force still predicts the phase well above chance. Its main weakness is
transition reliability: edge contacts can resemble rotation and produce early,
occasionally very large transition errors.

The clearest example is the worst nonhaptic test episode, where the model first
crosses 0.5 during an earlier edge-contact interval and predicts the transition
12.54 seconds early:

![Nonhaptic edge-contact failure](results/test_gallery/nonhaptic_batch_20260812-221913_episode_000002.jpg)

By contrast, this haptic test panel shows a sharp probability change around the
GT boundary:

![Haptic transition example](results/test_gallery/haptic_batch_20260810-194010_episode_000009.jpg)

## Inspect all test episodes

Open [the test gallery](results/test_gallery/index.html) to inspect all 20 haptic
and 20 nonhaptic held-out episodes. Every panel shows video frames one second
before, at, and one second after the GT transition together with the 10k,
50k, and 100k model-head probabilities, five-seed ranges, the fixed 0.5 threshold,
and first-crossing predicted transitions.

Open [the MP4 result gallery](results/test_videos/index.html) for rendered
test-only playback. Each of its 40 H.264 videos has the external-camera view on
top and a causal graph below. The graph reveals the 10k, 50k, and 100k five-seed
mean `P(rotation)` only up to the current video frame, with the three current
probabilities printed into the video.

For synchronized playback, start `viewer_server.py` and open
[http://localhost:18766](http://localhost:18766). The upper panel plays the
held-out video while the lower probability graph is revealed causally in real
time. Video seek and graph click remain synchronized.

## Reproduce

```bash
python3 experiment/hap-transition-detector/train_compare.py --device cuda
python3 experiment/hap-transition-detector/reevaluate_fixed_threshold.py --device cuda --threshold 0.5
python3 experiment/hap-transition-detector/make_test_gallery.py --device cuda
python3 experiment/hap-transition-detector/make_result_videos.py --device cuda
```

Detailed metrics are in [the generated report](results/REPORT.md) and
`results/results.json`.
