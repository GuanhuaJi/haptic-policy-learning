# 60-frame LSTM state history at 30 Hz

Two seed-0 runs compare the LSTM state-history encoder at approximately 1K
and 10K parameters. Both use the 150-episode 30 Hz Hexkey mix dataset and
train for 100,000 optimization steps.

```text
state history (B,60,9) -> LSTM(9, hidden=H) -> last hidden (B,H)
                         -> LayerNorm + Linear(H,256)
                         -> state-history embedding (B,256)

flow time (B) -> sinusoidal embedding + MLP -> (B,256)
concat -> AdaLN condition (B,512)
```

| scale | hidden width H | exact state-encoder parameters |
|---|---:|---:|
| ~1K | 2 | 876 |
| ~10K | 24 | 9,808 |

The 60 states span 2 seconds at 30 Hz. The action chunk is 48 steps (1.6
seconds), while image and force observation windows remain at two steps.
