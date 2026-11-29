# Hexkey mix: 20-frame state history

This recipe trains on the 10 Hz mixed dataset from
`RyogaYuzawa/FANUC85_Control@hexkey-single-20260805`:

- 100 `HexkeySingleTurn` episodes;
- 50 `HexkeySearchInsert` episodes;
- 150 episodes / 32,302 converted samples in the checked local dataset;
- absolute actions, action chunk 16 (1.6 s), force window 64;
- 100,000 training steps at batch 16 (about 50 dataset passes).

The generated configs are in [`state20_configs`](state20_configs). The LSTM
variant is the recommended first run; the MLP variant is an ablation using the
same inputs and training recipe.

## What changed

`FeatureDef.history` counts frames *before* the current frame. Therefore the
state feature uses `history=19`, which gives exactly 20 ordered states:

```text
state[t-19:t] (20 x 9) -> LSTM or MLP -> 256-D state embedding
                                             |
timestep -> timestep MLP -> 256-D embedding -+-> concat -> AdaLN action decoder
```

The state and image windows are independent. The release recipe's two image
frames (`images.history=1`) and two outer force steps are retained, so a
20-state run does not perform 20 DINO encodes per camera. At the start of an
episode, the dataloader left-pads the window by repeating the first state.

Relevant model options:

```json
{
  "state_encoder_type": "lstm",
  "state_encoder_hidden_dim": 256,
  "state_encoder_num_layers": 1,
  "state_encoder_dropout": 0.0
}
```

Set `state_encoder_type` to `mlp` for the fixed-window MLP baseline. `mean`
preserves the old behavior and old-checkpoint parameter names.

## Dataset conversion (only if the local converted dataset is absent)

Download and extract both `HexkeySingleTurn_part*.tar.gz` archives into one
`HexkeySingleTurn` directory, and extract `HexkeySearchInsert.tar.gz`. Then use
the release converter, which includes force-window extraction:

```bash
SLUG=fanuc85_hexkey_mix_10hz_fw64
PYTHONPATH=src .venv/bin/python \
  FANUC85_Control/processing/convert_fanuc_batch_to_robopolicy.py \
  FANUC85_Control/releases/hexkey-single-20260805/HexkeySingleTurn \
  FANUC85_Control/releases/hexkey-single-20260805/HexkeySearchInsert \
  --output-root datasets/$SLUG \
  --task-slug $SLUG \
  --hz 10 \
  --action-mode absolute \
  --image-size 256 \
  --distance-threshold-m 0 \
  --rotation-threshold-deg 0 \
  --force-window 64 \
  --config-out datasets/${SLUG}_runconfig.json
```

Use a dedicated `--output-root`; `--overwrite` removes that entire output
root. The expected report is 150 selected episodes, zero skipped episodes, and
about 32K samples. Starting training computes/caches task-filtered normalization
statistics if they are not present.

## Generate and validate configs

The eight checked-in configs (LSTM/MLP x seeds 0/21/42/77) can be regenerated:

```bash
.venv/bin/python experiment/hexkey_mix/make_state20_configs.py
```

For a machine with a different checkout location, edit `dataset.data_dir` and
`logging.out_dir` in the generated JSON files.

## Train

Start with the LSTM seed-0 run:

```bash
PYTHONPATH=src CUDA_VISIBLE_DEVICES=0 .venv/bin/python \
  scripts/policies/test_robot_flow_trainer_v2.py \
  --config experiment/hexkey_mix/state20_configs/hexkey_mix_A_10hz_chunk16_state20_lstm_seed0.json
```

Resume an interrupted run with `--resume latest`. After seed 0 is healthy,
train seeds 21, 42, and 77, then train the MLP configs as the controlled
ablation. Use `ckpt_final.pt` at step 100,000 for rollout evaluation, matching
the established release checkpoint policy; do not select the deployment model
from validation loss alone.

## Deployment

`FanucPolicyRuntime.predict` accepts histories ordered oldest to newest. Pass:

- `state`: up to 20 states (the runtime left-pads shorter startup histories);
- `external_bgr` and `wrist_bgr`: up to two frames each;
- `force_window`: the current `(64, 6)` wrench window.

Keep the release behavior: execute two action steps per inference call at
10 Hz, and stop after relative yaw is at least 85 degrees for about one second.
The lift is scripted because it is not represented in this dataset.
