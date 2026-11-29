# User-selected external-camera crop

The crop was selected in the bbox Web UI and locked before dataset generation:

```text
source frame:  640 x 480
crop_xywh:     (263, 220, 260, 260)
model image:   256 x 256
DINO input:    224 x 224
```

The original external-camera videos are unchanged. The aligned training shard
is stored under `datasets/fanuc85_hexkey_mix_30hz_fw64_extcrop_selected`, and
one separate `external_cropped.mp4` is exported for each of the 150 episodes
under `datasets/fanuc85_hexkey_external_crop_selected_episodes`.

Two paired seed-0 runs use the selected crop with otherwise identical settings:

- 60 robot-state frames at 30 Hz
- LSTM ~1K and ~10K state encoders
- 256-D state embedding
- 48-step action chunks
- 100,000 training steps
