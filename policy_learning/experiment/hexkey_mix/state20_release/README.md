# FANUC85 Hex-Key Mix: 20-Frame State-History DiT (2026-08-07)

Release for six completed 20-frame state-history runs, plus a controlled
four-run baseline-versus-crop comparison on the same 150 episodes.

## Shared setup

- Dataset: 100 `HexkeySingleTurn` + 50 `HexkeySearchInsert` episodes
- Converted dataset: `fanuc85_hexkey_mix_10hz_fw64`, 32,302 samples at 10 Hz
- Actions: absolute pose, 16-step chunk (1.6 s)
- Observations: 20 robot states, 2 image frames from external/wrist cameras
- Force: enabled, current 64 x 6 wrench window encoded as one context token
- DiT: 8 layers, model width 512, fused-query visual context
- State-history embedding: 256-D for every encoder size
- Training: batch 16, 100,000 steps, final-checkpoint policy
- Seed: 0

Source dataset release:
`RyogaYuzawa/FANUC85_Control@hexkey-single-20260805`.

## Original vs. state-history DiT route

Original model:

```text
state (B,2,9) -> mean over time -> (B,9) -> Linear(9,256)
               -> state embedding (B,256)
flow time (B) -> sinusoidal embedding + MLP -> (B,256)
concat -> AdaLN condition (B,512)
```

New LSTM models:

```text
state history (B,20,9) -> LSTM(9, hidden=H) -> last hidden (B,H)
                         -> LayerNorm + Linear(H,256)
                         -> state-history embedding (B,256)
flow time (B) -> sinusoidal embedding + MLP -> (B,256)
concat -> AdaLN condition (B,512)
```

New MLP models:

```text
state history (B,20,9) -> flatten (B,180)
                         -> MLP(180,H,H,256)
                         -> state-history embedding (B,256)
flow time (B) -> sinusoidal embedding + MLP -> (B,256)
concat -> AdaLN condition (B,512)
```

The 256-D state output is fixed. Only the encoder bottleneck width changes:

| encoder | scale | hidden width H | state-encoder parameters |
|---|---:|---:|---:|
| LSTM | ~1K | 2 | 876 |
| LSTM | ~10K | 24 | 9,808 |
| LSTM | ~100K | 124 | 99,208 |
| MLP | ~1K | 2 | 1,136 |
| MLP | ~10K | 22 | 10,376 |
| MLP | ~100K | 165 | 99,751 |

The visual/force context and action route are unchanged:

```text
2 frames x 2 cameras x 2 queries -> visual context (B,8,64)
current force window -> force token (B,1,64)
context = (B,9,64)

noisy actions (B,16,7) -> Linear(7,512) + position embedding
-> 8 DiT blocks [AdaLN + self-attn + context cross-attn + FFN]
-> flow velocity (B,16,7)
```

## 20-frame runs and assets (complete)

| encoder | scale | seed | planned config | planned final checkpoint | planned loss curve |
|---|---:|---:|---|---|---|
| LSTM | ~1K | 0 | `hexkey_mix_A_10hz_chunk16_state20_lstm_p1k_seed0.json` | `hexkey_mix_A_10hz_chunk16_state20_lstm_p1k_seed0_ckpt_final.pt` | `hexkey_mix_A_10hz_chunk16_state20_lstm_p1k_seed0_loss_curves.png` |
| LSTM | ~10K | 0 | `hexkey_mix_A_10hz_chunk16_state20_lstm_p10k_seed0.json` | `hexkey_mix_A_10hz_chunk16_state20_lstm_p10k_seed0_ckpt_final.pt` | `hexkey_mix_A_10hz_chunk16_state20_lstm_p10k_seed0_loss_curves.png` |
| LSTM | ~100K | 0 | `hexkey_mix_A_10hz_chunk16_state20_lstm_p100k_seed0.json` | `hexkey_mix_A_10hz_chunk16_state20_lstm_p100k_seed0_ckpt_final.pt` | `hexkey_mix_A_10hz_chunk16_state20_lstm_p100k_seed0_loss_curves.png` |
| MLP | ~1K | 0 | `hexkey_mix_A_10hz_chunk16_state20_mlp_p1k_seed0.json` | `hexkey_mix_A_10hz_chunk16_state20_mlp_p1k_seed0_ckpt_final.pt` | `hexkey_mix_A_10hz_chunk16_state20_mlp_p1k_seed0_loss_curves.png` |
| MLP | ~10K | 0 | `hexkey_mix_A_10hz_chunk16_state20_mlp_p10k_seed0.json` | `hexkey_mix_A_10hz_chunk16_state20_mlp_p10k_seed0_ckpt_final.pt` | `hexkey_mix_A_10hz_chunk16_state20_mlp_p10k_seed0_loss_curves.png` |
| MLP | ~100K | 0 | `hexkey_mix_A_10hz_chunk16_state20_mlp_p100k_seed0.json` | `hexkey_mix_A_10hz_chunk16_state20_mlp_p100k_seed0_ckpt_final.pt` | `hexkey_mix_A_10hz_chunk16_state20_mlp_p100k_seed0_loss_curves.png` |

Each row has its resolved JSON config, final step-100k checkpoint, and
loss-curve PNG. Intermediate checkpoints and the dataset are not uploaded.

## User-selected external crop comparison (training)

Source implementation and experiment configs: `YixiaoWang7/robopolicy@JGH_LSTM`.

The comparison keeps the original 10 Hz timing, 20-state history, 256-D state
embedding, and DiT width unchanged:

```text
state history (B,20,9) -> LSTM(9, hidden=H) -> last hidden (B,H)
                         -> LayerNorm + Linear(H,256)
                         -> state-history embedding (B,256)
flow time (B) -> sinusoidal embedding + MLP -> (B,256)
concat -> AdaLN condition (B,512)

noisy actions (B,16,7) -> 8 DiT blocks -> flow velocity (B,16,7)
```

- State history: 20 frames at 10 Hz (2.0 s)
- Action chunk: 16 steps at 10 Hz (1.6 s)
- Image history: 2 frames from external and wrist cameras
- Force history: 2 observations of a 64 x 6 wrench window
- Training: batch 16, seed 0, 100,000 steps

### Dataset and shard paths

Paths are relative to the repository root. HDF5 and wrist shards are
byte-identical between the two conditions; only the external-camera shard is
rebuilt for the selected crop.

| condition | dataset root / name | samples | external source ROI | HDF5 shard | external MP4 shard | wrist MP4 shard |
|---|---|---:|---|---|---|---|
| baseline | `datasets/fanuc85_hexkey_mix_10hz_fw64` | 32,302 | centered 480 x 480 from 640 x 480 | `fanuc85_hexkey_mix_10hz_fw64/shards/shard_000.hdf5` | `fanuc85_hexkey_mix_10hz_fw64/videos_shards/external/shard_000.mp4` | `fanuc85_hexkey_mix_10hz_fw64/videos_shards/wrist/shard_000.mp4` |
| selected external crop | `datasets/fanuc85_hexkey_mix_10hz_fw64_extcrop_selected` | 32,302 | `xywh=(263,220,260,260)` from 640 x 480 | `fanuc85_hexkey_mix_10hz_fw64/shards/shard_000.hdf5` | `fanuc85_hexkey_mix_10hz_fw64/videos_shards/external/shard_000.mp4` | `fanuc85_hexkey_mix_10hz_fw64/videos_shards/wrist/shard_000.mp4` |

The selected crop is also exported as 150 independent files:

```text
datasets/fanuc85_hexkey_external_crop_selected_episodes_10hz/
  <HexkeySingleTurn|HexkeySearchInsert>/<episode_id>/external_cropped.mp4
```

### Placeholder crop runs and four-run comparison

| condition | encoder scale | hidden H | exact encoder params | config | final checkpoint | loss curve | status |
|---|---:|---:|---:|---|---|---|---|
| baseline | ~1K | 2 | 876 | `hexkey_mix_A_10hz_chunk16_state20_lstm_p1k_seed0.json` | `hexkey_mix_A_10hz_chunk16_state20_lstm_p1k_seed0_ckpt_final.pt` | `hexkey_mix_A_10hz_chunk16_state20_lstm_p1k_seed0_loss_curves.png` | complete |
| baseline | ~10K | 24 | 9,808 | `hexkey_mix_A_10hz_chunk16_state20_lstm_p10k_seed0.json` | `hexkey_mix_A_10hz_chunk16_state20_lstm_p10k_seed0_ckpt_final.pt` | `hexkey_mix_A_10hz_chunk16_state20_lstm_p10k_seed0_loss_curves.png` | complete |
| selected external crop | ~1K | 2 | 876 | `hexkey_mix_A_10hz_chunk16_state20_lstm_p1k_seed0_extcrop_selected.json` | `hexkey_mix_A_10hz_chunk16_state20_lstm_p1k_seed0_extcrop_selected_ckpt_final.pt` | `hexkey_mix_A_10hz_chunk16_state20_lstm_p1k_seed0_extcrop_selected_loss_curves.png` | training |
| selected external crop | ~10K | 24 | 9,808 | `hexkey_mix_A_10hz_chunk16_state20_lstm_p10k_seed0_extcrop_selected.json` | `hexkey_mix_A_10hz_chunk16_state20_lstm_p10k_seed0_extcrop_selected_ckpt_final.pt` | `hexkey_mix_A_10hz_chunk16_state20_lstm_p10k_seed0_extcrop_selected_loss_curves.png` | training |

The two baseline rows already have their assets in this release. Each crop
placeholder receives its resolved JSON config, final step-100k checkpoint, and
loss-curve PNG after completion. Datasets and intermediate checkpoints are not
uploaded.
