# FANUC85 HexkeySingleTurnV2: State-History Auxiliary-Loss Comparison (2026-08-08)

This release tracks four controlled 100K-step experiments designed to make the
20-state proprioceptive history action-relevant without removing either of the
two vision cameras. It follows the structure of the 2026-08-07 state-history
release while using only the `HexkeySingleTurnV2` dataset.

## Shared training configuration

- Source release: `RyogaYuzawa/FANUC85_Control@hexkey-single-20260805`
- Original archive: `HexkeySingleTurnV2.tar.gz`
- Converted dataset: `fanuc85_hexkey_single_v2_10hz_fw64`
- Data: 100 episodes / 22,587 samples
- Split: 10% validation, `split_seed=5`
- Sampling rate: 10 Hz
- State history: 20 ordered states (approximately 2 seconds)
- Vision: `history=1`, giving 2 frames from both external and wrist cameras
- Force: `history=1`, giving 2 observations of the 64 x 6 wrench window
- Action: absolute pose, 16-step chunk (1.6 seconds)
- Batch size: 16
- Seed: 0
- Training: 100,000 steps for every run
- Checkpoint interval: 10,000 steps; final-checkpoint policy

## A-D design

The V2 dataset does not contain an explicit subtask-completion label. Run C
therefore uses future actions only as a training target to mine hard pairs with
similar current state but different required future action. No future action is
used as an input at inference time.

| run | state design | hidden H | exact state encoder params | train-only auxiliary params | loss / dropout additions |
|---|---|---:|---:|---:|---|
| A | existing absolute-state LSTM baseline | 24 | 9,808 | 0 | flow-matching velocity MSE only |
| B | latest state plus an LSTM over relative state and first differences | 24 | 12,994 | 1,125 | A + multi-lag relative-trajectory reconstruction (`lambda=0.10`) |
| C | same relative-trajectory encoder as B | 24 | 12,994 | 1,125 | B + same-current-state / different-future-action hard-pair contrastive loss (`lambda=0.05`) |
| D | same design as C with a wider trajectory bottleneck | 32 | 17,490 | 1,485 | C + balanced modality dropout: 80% full, 5% external-drop, 5% wrist-drop, 5% both-vision-drop, 5% state-drop |

The reconstruction targets are normalized relative state at lags
`[1, 3, 7, 11, 19]` from the newest state. This prevents the auxiliary task
from being solved by copying only the current absolute pose. The hard-pair loss
acts on the trajectory bottleneck and is weighted toward batch pairs whose
newest states are close but whose target action chunks differ.

## Four-run comparison placeholder

| run | training data configuration | action chunk | state history | image history | LSTM H | exact state encoder params | train steps | planned config | planned final checkpoint | planned loss curve | status |
|---|---|---:|---:|---:|---:|---:|---:|---|---|---|---|
| A | source: `HexkeySingleTurnV2.tar.gz`<br>dataset: `fanuc85_hexkey_single_v2_10hz_fw64`<br>100 episodes / 22,587 samples<br>val 10% (`split_seed=5`), batch 16 | 16 | 20 | 1 (2 frames) | 24 | 9,808 | 100K | `hexkey_single_v2_A_10hz_chunk16_state20_lstm_h24_baseline_seed0.json` | `hexkey_single_v2_A_10hz_chunk16_state20_lstm_h24_baseline_seed0_ckpt_final.pt` | `hexkey_single_v2_A_10hz_chunk16_state20_lstm_h24_baseline_seed0_loss_curves.png` | running; started 2026-08-08 06:35 UTC |
| B | source: `HexkeySingleTurnV2.tar.gz`<br>dataset: `fanuc85_hexkey_single_v2_10hz_fw64`<br>100 episodes / 22,587 samples<br>val 10% (`split_seed=5`), batch 16 | 16 | 20 | 1 (2 frames) | 24 | 12,994 | 100K | `hexkey_single_v2_B_10hz_chunk16_state20_lstm_h24_relative_traj_seed0.json` | `hexkey_single_v2_B_10hz_chunk16_state20_lstm_h24_relative_traj_seed0_ckpt_final.pt` | `hexkey_single_v2_B_10hz_chunk16_state20_lstm_h24_relative_traj_seed0_loss_curves.png` | running; started 2026-08-08 06:35 UTC |
| C | source: `HexkeySingleTurnV2.tar.gz`<br>dataset: `fanuc85_hexkey_single_v2_10hz_fw64`<br>100 episodes / 22,587 samples<br>val 10% (`split_seed=5`), batch 16 | 16 | 20 | 1 (2 frames) | 24 | 12,994 | 100K | `hexkey_single_v2_C_10hz_chunk16_state20_lstm_h24_relative_traj_alias_seed0.json` | `hexkey_single_v2_C_10hz_chunk16_state20_lstm_h24_relative_traj_alias_seed0_ckpt_final.pt` | `hexkey_single_v2_C_10hz_chunk16_state20_lstm_h24_relative_traj_alias_seed0_loss_curves.png` | running; started 2026-08-08 06:35 UTC |
| D | source: `HexkeySingleTurnV2.tar.gz`<br>dataset: `fanuc85_hexkey_single_v2_10hz_fw64`<br>100 episodes / 22,587 samples<br>val 10% (`split_seed=5`), batch 16 | 16 | 20 | 1 (2 frames) | 32 | 17,490 | 100K | `hexkey_single_v2_D_10hz_chunk16_state20_lstm_h32_relative_traj_alias_moddrop_seed0.json` | `hexkey_single_v2_D_10hz_chunk16_state20_lstm_h32_relative_traj_alias_moddrop_seed0_ckpt_final.pt` | `hexkey_single_v2_D_10hz_chunk16_state20_lstm_h32_relative_traj_alias_moddrop_seed0_loss_curves.png` | running; started 2026-08-08 06:35 UTC |

The four resolved JSON configs are attached to this release. Each row will
receive its final step-100K checkpoint and loss curve after training completes.
The comparison table will then be updated with final validation metrics and
modality-reliance diagnostics.

## Planned evaluation

All four final checkpoints will be evaluated with paired full,
state-shuffle, past-only-shuffle, reverse, repeat-newest, vision-shuffle, and
force-shuffle conditions. In addition to full-validation metrics, the report
will include an ambiguous-state subset containing samples with similar newest
state and dissimilar target action chunks. The primary history-use metric is
the degradation from full history to repeat-newest or past-only-shuffled input
on that subset, rather than state shuffle alone.
