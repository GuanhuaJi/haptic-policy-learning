# Bolt-focused external-camera crop

The fixed external camera records 640 x 480 frames. The existing conversion
uses the centered 480 x 480 square, which leaves the bolt small relative to the
robot body and background.

The bolt-focused condition uses this source-space ROI:

```text
external source: 640 x 480
crop_xywh:        (160, 160, 320, 320)
converted image:  256 x 256
DINO train crop:  224 x 224
```

The 320 x 320 source ROI is larger than DINO's 224 x 224 input. It retains the
bolt, hex key, gripper tip, and nearby fixture while increasing their apparent
scale. The wrist-camera preprocessing is unchanged.

Two paired 100k-step runs keep all other settings identical to the 60-frame,
30 Hz LSTM baseline:

- LSTM ~1K (876 state-encoder parameters), seed 0
- LSTM ~10K (9,808 state-encoder parameters), seed 0

At deployment, `model.external_crop_xywh` makes `FanucPolicyRuntime` apply the
same source ROI before resizing.
