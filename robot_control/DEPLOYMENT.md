# FANUC Policy Deployment

This repo deploys trained RoboPolicy checkpoints on the FANUC robot using:

- `run-policy-client.sh`: starts the policy server and the robot/camera deployment client.
- `deploy/policy_client.py`: reads robot state, camera frames, force data, runs inference, sends robot commands, and records deployment results.
- `command.txt`: copy-paste command blocks for known checkpoints.

## Basic Run Order

Start from the FANUC control repo:

```bash
cd /home/msc/Desktop/FANUC85_Control
```

Make sure the robot RTOS side is running and sending state to Ubuntu. Then run one deploy command block from `command.txt`, for example:

```bash
CHECKPOINT=/home/msc/Desktop/FANUC85_Control/square_vision_noforce_release/square_haptic_vision_ep60_ckpt_final.pt \
CONFIG=/home/msc/Desktop/FANUC85_Control/square_vision_noforce_release/square_haptic_vision_ep60.json \
./run-policy-client.sh \
  --anchor /home/msc/Desktop/FANUC85_Control/dataset/square_haptic/anchor.json \
  --picture-anchor /home/msc/Desktop/FANUC85_Control/dataset/square_haptic/picture_anchor.json \
  --control-hz 30 \
  --wire-force-compensation-json /home/msc/Desktop/FANUC85_Control/log/wire_force_yaw_20260616-142651/wire_force_yaw_compensation.json
```

`run-policy-client.sh` starts:

1. `robopolicy/scripts/policies/fanuc_policy_server.py`
2. `deploy/policy_client.py`

When the client exits, the script asks the policy server to quit and cleans it up.

## Required Paths

Each deployment needs:

- `CHECKPOINT`: model weights, usually `checkpoints/ckpt_final.pt` or `*_ckpt_final.pt`.
- `CONFIG`: matching resolved config JSON.
- `--anchor`: robot start pose.
- `--picture-anchor`: optional pose for taking the final whiteboard picture.

Use the haptic anchor for haptic-trained tasks:

```bash
--anchor /home/msc/Desktop/FANUC85_Control/dataset/line_haptic/anchor.json
--picture-anchor /home/msc/Desktop/FANUC85_Control/dataset/line_haptic/picture_anchor.json
```

Use the nonhaptic anchor for nonhaptic-trained tasks:

```bash
--anchor /home/msc/Desktop/FANUC85_Control/dataset/line_nonhaptic/anchor.json
--picture-anchor /home/msc/Desktop/FANUC85_Control/dataset/line_nonhaptic/picture_anchor.json
```

## Key Controls

When `--picture-anchor` is provided:

- `Space`: start rollout and recording.
- `p`: end rollout, save recording, move to picture anchor, capture D435 image, then wait for outcome label.
- `r`: return to start anchor only when idle.
- `t`: mark the stopped rollout as success.
- `f`: mark the stopped rollout as failure.
- `d`: discard the stopped rollout entirely.
- `q` or `Esc`: quit.

When no `--picture-anchor` is provided:

- `Space`: start rollout and recording.
- `r`: stop rollout and return to anchor.
- `t/f/d`: label or discard stopped rollout.
- `q` or `Esc`: quit.

## Camera Fresh-Frame Gate

Before every policy inference, the client waits for a fresh D435 and D405 frame. It will not reuse an old camera image for the next action chunk.

The client reads state and image history lengths from the policy server's
checkpoint info, overriding the launch-time defaults. For example, a
state-20/image-2 model retains 20 executed robot states while sending only the
newest two frames from each camera. A new deployment episode clears old history.
The default `--history-padding auto` reads the padding rule from the checkpoint
through the policy server. New checkpoints use `first`, repeating the first
observation in missing history slots. Legacy checkpoints (including the original
20261002 release) use `current`, repeating the current observation. An older
server that does not advertise this field falls back to `current`; update both
repos before deploying a newly trained checkpoint. Explicit `first` and `current`
flags remain available for compatibility.

## Policy Gripper Actions

Checkpoints with a trailing gripper action (8D quaternion or 5D scalar-yaw)
automatically enable policy gripper control. Before starting, either complete a
manual `o` / `c` command or declare the gripper's existing state:

```bash
--initial-gripper-state closed
```

Use `open` instead if it is open. This flag only initializes the model's state;
it does not move the gripper. The state follows successful open/close commands,
not measured jaw position. Policy outputs at or below 0.4 request open, at or
above 0.6 request close, and intermediate outputs retain the current state.
Commands are serialized, repeated targets are suppressed, and a failed command
pauses policy execution until a successful manual command restores the state.
Pose-only checkpoints retain their original zero gripper inputs, and anchor
returns do not issue gripper commands.

For the 20261002 checkpoint, keep `--action-mode absolute --rotation-encoding
quat --control-hz 10`. The checkpoint and training code need no changes for these
deployment fixes. `--exec-steps` and `--pipeline` remain explicit launch choices.

Default timeout:

```bash
--fresh-frame-timeout-s 2.0
```

Behavior:

- If new frames arrive within the timeout, inference starts automatically.
- If no fresh frame arrives before timeout, rollout pauses.
- Press `Space` again after the cameras recover.

To tolerate short camera stalls:

```bash
--fresh-frame-timeout-s 5.0
```

## Control Rate

Use `--control-hz` to control how fast actions inside a predicted chunk are sent.

Common settings:

```bash
--control-hz 30
```

or:

```bash
--control-hz 10
```

For models trained without resampling, prefer matching the deployment rate to the collection/training rate, usually `30Hz`.

## Action Mode

Default deployment action mode is delta:

```bash
--action-mode delta
```

Delta action means the policy output is interpreted relative to the current rollout state. This is the default and usually does not need to be specified.

## Rotation Encoding

Quaternion-trained models use the default `--rotation-encoding quat`. Models
trained from scalar-yaw datasets must instead be launched with:

```bash
--rotation-encoding yaw
```

Predicted quaternions are normalized before yaw decoding; non-finite or
near-zero quaternions reject the policy action. With `--stream-hz`, position and
commanded yaw are interpolated separately, and the discrete gripper action is
dispatched once per waypoint. Both pose-only and pose-plus-gripper actions are
supported.

Yaw mode sends a 6D state `[x,y,z,yaw_deg,gripper0,gripper1]` and decodes 4D
actions `[x,y,z,yaw_deg]`. The deployment setting must match the dataset and
checkpoint encoding.

## Force Input And Wire Compensation

Some checkpoints were trained with force input. Some are vision-only/no-force.

The deploy client can provide force windows when the model expects force:

- window shape: `(64, 6)`
- columns:

```text
corrected_Fx_N, corrected_Fy_N, corrected_Fz_N, Tx_Nm, Ty_Nm, Tz_Nm
```

The `--wire-force-compensation-json` argument subtracts calibrated camera-wire force from measured force:

```bash
--wire-force-compensation-json /home/msc/Desktop/FANUC85_Control/log/wire_force_yaw_20260616-142651/wire_force_yaw_compensation.json
```

For no-force models, this flag does not make the model use force. It is still useful for corrected force feedback/logging on the robot side.

## Deployment Recording Output

By default, recordings are saved in a directory named after the exact
checkpoint filename. This prevents recordings from different models or
training snapshots from being mixed together.

For normal layout:

```text
model_folder/checkpoints/ckpt_final.pt
```

recordings go to:

```text
model_folder/checkpoints/ckpt_final/deploy_recordings
```

For flat release checkpoints:

```text
line_vision_noforce_release/line_haptic_vision_ep20_ckpt_final.pt
```

recordings go to:

```text
line_vision_noforce_release/line_haptic_vision_ep20_ckpt_final/deploy_recordings
```

An interim checkpoint such as `model_ckpt_interim_step0060000.pt` therefore
uses `model_ckpt_interim_step0060000/deploy_recordings`, independently of the
final checkpoint and every other interim step. Set `POLICY_RECORD_ROOT`
explicitly only when a custom recording location is required.

Each recording folder is renamed by outcome, for example:

```text
success_20260618-162011
fail_20260618-162055
```

If `--picture-anchor` is used, the picture-anchor capture is saved inside:

```text
deploy_recordings/<episode>/picture_anchor/d435_picture.png
```

## Useful Troubleshooting

If the policy server port is busy:

```bash
lsof -i :9555
```

Then kill the stale process if needed:

```bash
kill <PID>
```

If RealSense camera access fails, check connected devices:

```bash
rs-enumerate-devices --compact
```

Close RealSense Viewer or any old recorder/deploy process before running deployment.

If the camera stream freezes during rollout, use a longer fresh-frame timeout:

```bash
--fresh-frame-timeout-s 5.0
```

If the camera recovers before timeout, rollout continues automatically. If timeout is exceeded, rollout pauses and waits for `Space`.
