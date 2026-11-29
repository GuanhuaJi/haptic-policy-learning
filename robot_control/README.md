# FANUC85 Control And Data Collection

This repository contains the Ubuntu-side control and data-collection tools for the FANUC85 setup.

The current workflow is:

```text
Windows haptic UI -> Ubuntu robot controller -> FANUC RTOS
Camera recorder UI -> robot controller recording handshake
D435/D405 videos + robot logs -> robopolicy training dataset
```

## Environments

The RealSense/control environment is:

```bash
conda activate fanuc-realsense
```

Environment specs are kept in:

```text
environment-realsense.yml
requirements-realsense.txt
```

Raw recordings are written under `dataset/`, which is intentionally ignored by git.

## Main Files

Robot/control:

```text
3-admittance_controller_consolidate.py
fanucController.py
admittance_controller.py
run-robot-controller.sh
```

Recording:

```text
recording/camera_recorder_server.py
recording/episode_recorder.py
recording/robot_episode_logger.py
run-camera-recorder-server.sh
```

Processing:

```text
processing/convert_fanuc_batch_to_robopolicy.py
processing/validate_robopolicy_dataset.py
run-convert-last-batch-to-robopolicy.sh
```

Deployment:

```text
deploy/policy_client.py
run-policy-client.sh
DEPLOYMENT.md
```

Marker grading:

```text
marker_detector/extract_whiteboard_circle.py
marker_detector/live_circle_grader.py
marker_detector/extract_whiteboard_square.py
marker_detector/live_square_grader.py
```

Calibration / analysis helpers:

```text
scripts/calibrate_wire_force_vs_yaw.py
```

Legacy receiver/monitor helpers:

```text
1-receiver-from-rtos/
2-receiver-from-windows/
4-monitor/
```

## Robot Controller

Start the robot controller:

```bash
cd /home/msc/Desktop/FANUC85_Control
./run-robot-controller.sh
```

With gripper yaw locked:

```bash
LOCK_GRIPPER_YAW=1 ./run-robot-controller.sh
```

With a custom locked yaw:

```bash
LOCK_GRIPPER_YAW=1 LOCKED_YAW=15 ./run-robot-controller.sh
```

The controller listens for the Windows haptic stream on:

```text
0.0.0.0:9000
```

Expected Windows payload:

```text
t_sec,x_mm,y_mm,z_mm,roll_deg,valid
```

Commands are sent to the robot only when `valid == 1`.

The robot controller also listens for camera-recorder recording requests on:

```text
127.0.0.1:9300
```

### Wire Force Compensation For Haptics

The force sent back to Windows can be corrected for camera-wire force before it
drives haptic feedback. First run the wire-force calibration script, then start
the robot controller with the generated compensation JSON:

```bash
./run-robot-controller.sh \
  --wire-force-compensation-json log/wire_force_yaw_YYYYMMDD-HHMMSS/wire_force_yaw_compensation.json
```

With this option enabled:

```text
robot control / impedance: uses raw Fx/Fy/Fz
Windows haptic echo: uses Fx/Fy/Fz minus interpolated wire force at current yaw
CSV logs: save raw force, wire-force estimate, and corrected force
```

To also show a live 3D force-vector viewer while the controller runs:

```bash
./run-robot-controller.sh \
  --wire-force-compensation-json log/wire_force_yaw_YYYYMMDD-HHMMSS/wire_force_yaw_compensation.json \
  --plot-force-vector
```

By default the viewer shows the same corrected force sent to Windows haptics. To
plot another vector:

```bash
--force-plot-source raw        # raw force sensor vector
--force-plot-source corrected  # compensated vector sent to Windows
--force-plot-source wire       # estimated wire-force vector
```

## Camera Recorder

Start a new recording batch:

```bash
cd /home/msc/Desktop/FANUC85_Control
./run-camera-recorder-server.sh
```

Resume an existing batch:

```bash
./run-camera-recorder-server.sh --resume-batch dataset/batch_YYYYMMDD-HHMMSS
```

The recorder opens:

```text
D435 -> external
D405 -> wrist
640x480 @ 30 FPS
```

Each new recorder session creates:

```text
dataset/batch_YYYYMMDD-HHMMSS/
  batch_metadata.json
  anchor.json                # after pressing a
  episode_000001/
  episode_000002/
  ...
```

### Recorder Keys

Use the camera recorder window:

```text
a = save current robot pose as anchor before data collection starts
s = start trajectory
e = end and save trajectory, then wait for t/f outcome
d = end, delete trajectory entirely, do not count it, and return to anchor
t = mark the saved pending trajectory as success
f = mark the saved pending trajectory as fail
c = cancel automatic return-to-anchor
r = return to anchor
v = review saved trajectories
q / Esc = quit
```

Inside `v` review mode:

```text
Up / Down (or k / j) = select a trajectory
p = replay the selected external and wrist videos side by side
Space = pause/resume video replay
q / Esc = close video replay and return to the review list
t / f = change the selected trajectory outcome
d twice = permanently delete the selected trajectory
g = show the selected trajectory's force plot
v / Esc = exit review mode
```

Video replay is camera-only and never sends commands to the robot.

After the first trajectory is started in a batch, the saved anchor is locked and `a` will no longer overwrite it.

Hard-discarded trajectories are deleted and removed from the batch metadata, as
if they never happened. Failed saved trajectories are kept on disk with
`status=discarded` and `outcome=fail`. Training conversion only uses
`status=complete` episodes.

When resuming a batch, the recorder:

- reads `batch_metadata.json`
- continues the next episode number
- reads `anchor.json` if present
- sends the saved anchor back to the robot controller

### Draw Tasks

For whiteboard drawing tasks, the recorder can save two anchors:

```text
a = start anchor
p = picture anchor
```

Start circle or square drawing collection with:

```bash
./run-camera-recorder-server.sh --task draw_circle
./run-camera-recorder-server.sh --task draw_square
```

In draw modes, pressing `e` stops and saves the trajectory, moves to the
picture anchor, captures the D435 whiteboard image, scores the drawing, and
then waits there so the board can be cleaned. Press `r` to return to the start
anchor after cleaning.

Scores are saved under each episode:

```text
episode_XXXXXX/whiteboard_score/
  whiteboard_corrected.png
  whiteboard_debug_overlay.png
  circle_score.json or square_score.json
```

## Convert For robopolicy

Convert the latest batch:

```bash
cd /home/msc/Desktop/FANUC85_Control
./run-convert-last-batch-to-robopolicy.sh
```

Convert a specific batch:

```bash
./run-convert-last-batch-to-robopolicy.sh dataset/batch_YYYYMMDD-HHMMSS
```

The converter writes to:

```text
/home/msc/Desktop/robopolicy/data/fanuc_haptic
```

It also writes/updates the robopolicy config:

```text
/home/msc/Desktop/robopolicy/src/policies/config/fanuc_haptic_1s.json
```

Only episodes with:

```json
"status": "complete"
```

are converted. Discarded or incomplete episodes are skipped.

The converted training data is aligned at 30 Hz and stores:

```text
actions: target position + target yaw quaternion
state: current robot pose + yaw quaternion + gripper placeholder
images: external + wrist, 256x256
```

Optional converter arguments:

```bash
--distance-threshold-m 0.005    # keep samples after >= 5 mm current-position motion
--rotation-threshold-deg 10     # also keep samples after >= 10 deg target-yaw motion
--rotation-threshold-deg 0      # disable rotation-triggered resampling
--action-mode absolute          # absolute target pose actions
--action-mode delta             # position delta + yaw delta actions
```

For delta-action datasets, deployment must also use delta mode. The policy
client defaults to `--action-mode delta`.

## Policy Deployment

Policy deployment uses the separate `robopolicy` environment for inference and
this repository for RealSense, robot UDP, safety checks, and keyboard control.

Do not run this at the same time as `./run-robot-controller.sh`, because the
policy client owns the RTOS UDP ports directly.

For the detailed deployment checklist, key behavior, recording layout, and
troubleshooting notes, see:

```text
DEPLOYMENT.md
```

Example with an absolute-action transformer checkpoint:

```bash
cd /home/msc/Desktop/FANUC85_Control

CHECKPOINT=/home/msc/Desktop/FANUC85_Control/fanuc_haptic_230351_dist005_image_transformer/checkpoints/ckpt_final.pt \
CONFIG=/home/msc/Desktop/FANUC85_Control/fanuc_haptic_230351_dist005_image_transformer/run_config.resolved.json \
./run-policy-client.sh \
  --anchor /home/msc/Desktop/FANUC85_Control/dataset/batch_20260526-230351/anchor.json \
  --exec-steps 8 \
  --action-mode absolute
```

Keys:

```text
startup -> automatically return to the explicit anchor
Space   -> start continuous policy rollout
r       -> stop rollout and return to anchor when no picture anchor is used
p       -> with picture anchor: stop/save, move to picture anchor, capture D435 image
t / f   -> label the stopped rollout as success / failure
d       -> discard the stopped rollout
q / Esc -> quit
```

By default, Space starts continuous inference/execution chunks until `r` is
pressed. To execute only one chunk per Space press:

```bash
--space-mode chunk
```

Before every policy inference, the client waits for a fresh D435 and D405 frame.
It will not reuse the previous camera image for a new action chunk. If no fresh
frame arrives before the timeout, rollout pauses instead of sending stale images
to the model:

```bash
--fresh-frame-timeout-s 2.0
```

Use a longer timeout if the cameras occasionally stall and recover:

```bash
--fresh-frame-timeout-s 5.0
```

If a checkpoint was trained with force input, the deploy client sends the latest
64-sample force/torque window to the policy. The force columns are:

```text
corrected_Fx_N, corrected_Fy_N, corrected_Fz_N, Tx_Nm, Ty_Nm, Tz_Nm
```

For no-force checkpoints, the same deploy command can still pass
`--wire-force-compensation-json`; that only affects corrected force feedback and
logging, not the model inputs.

## Wire Force Calibration

If the camera cable applies a yaw-dependent force to the gripper, calibrate that
force while the robot is not touching anything:

```bash
cd /home/msc/Desktop/FANUC85_Control
python3 scripts/calibrate_wire_force_vs_yaw.py \
  --yaw-min-deg -180 \
  --yaw-max-deg 180 \
  --yaw-step-deg 10 \
  --settle-s 1.0 \
  --sample-s 2.0 \
  --command-hz 30
```

Do not run this at the same time as `./run-robot-controller.sh` or
`./run-policy-client.sh`, because the calibration script owns the RTOS UDP
ports directly.

The calibration output is written under:

```text
log/wire_force_yaw_YYYYMMDD-HHMMSS/
  wire_force_yaw_raw.csv
  wire_force_yaw_summary.csv
  wire_force_yaw_compensation.json
```

For a delta-action checkpoint, use:

```bash
--action-mode delta
```

## Typical Collection Session

1. Start robot controller:

```bash
./run-robot-controller.sh
```

2. Start camera recorder:

```bash
./run-camera-recorder-server.sh
```

3. In the camera recorder window:

```text
a -> save anchor before first demo
s -> start demo
e -> save demo and return to anchor
s/e -> collect more demos
d -> mark a bad demo discarded and return to anchor
c -> cancel automatic return-to-anchor
q -> close batch
```

4. Convert for training:

```bash
./run-convert-last-batch-to-robopolicy.sh
```

## Training

Training happens in the separate `robopolicy` repo/environment.

From `/home/msc/Desktop/robopolicy`:

```bash
./run-fanuc-haptic-training.sh
```

This repository only records and converts the data.
