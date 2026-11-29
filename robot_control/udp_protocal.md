# TwinHaptic UDP protocol — TWIN1 / TWIN1R


Shared wire contract between the Windows haptic sender (this `gui-app`) and the
Ubuntu robot side (`3-admittance_controller_consolidate.py` / `fanucController.py`).
Ratified by both sides 2026-06-24. This **supersedes** the legacy field-count
discrimination (the old 6 / 8 / 12-field forms) — parsing is now by an explicit
**version tag in field 0**, never by field count.


> ⚠️ **Not yet implemented.** `main` still ships the legacy field-count format
> (see *Current state on `main`* below). Grip ownership is **resolved**: grip is
> a live, first-class uplink feature with both ends already implemented and in
> sync — see *Grip*.


## Transport


- Best-effort UDP, ASCII, one packet = one `\n`-terminated line.
- **Uplink** (Windows → Ubuntu): default `192.168.1.201:9000`, ~1 kHz (one packet per servo tick).
- **Downlink** (Ubuntu → Windows): default RX port `9001`.
- Windows emits ~1 kHz; Ubuntu consumes latest-wins at ~100 Hz (RTOS `TARGET_RATE_HZ=100`). No need to rate-match — do not slow the uplink.


## Uplink — `TWIN1` (Windows → Ubuntu)


```
TWIN1, t, x, y, z, qx, qy, qz, qw, valid, grip_open, grip_close, grip_speed, grip_current, grip_grasp_step, grip_contact_threshold
```


| Field | Meaning |
|---|---|
| `TWIN1` | version tag (literal) |
| `t` | seconds since GUI start |
| `x, y, z` | pen position, **mm**, relative to the startup-captured origin (Space re-captures) |
| `qx, qy, qz, qw` | pen **absolute** orientation, quaternion, **scalar-last**, normalized, in the **pen base frame** (see below) |
| `valid` | `1` while foot pedal (`S`) held, else `0` |
| `grip_open`, `grip_close` | **edge-triggered** open/close pulses — see *Grip* |
| `grip_speed, grip_current, grip_grasp_step, grip_contact_threshold` | gripper runtime config, clamped before send |


- Orientation is sent **absolute** (pedal-independent). The robot side owns the
  pedal latch and the delta — see *Relative-increment semantics*.
- All grip fields are **first-class and live** (both ends implemented) — not a
  dormant reserve. See *Grip*.


### Current state on `main` (legacy, pre-TWIN1)


`main` does **not** yet emit `TWIN1`. The GUI currently sends a 12-field,
untagged line (`UdpSender.cpp` / `UdpSender.hpp`), added by Yuzawa in
`daa51c1` (2026-06-23) and `d489964` (2026-06-24):


```
t, x, y, z, yaw, valid, GripOpen, GripClose, speed, current, grasp_step_mm, contact_threshold
```


- `GripOpen` / `GripClose` — one-shot trigger bits for the Ubuntu gripper controller.
- `speed, current, grasp_step_mm, contact_threshold` — gripper runtime config,
  clamped before send (defaults 80 mm/s, 0.40 A, 5 mm, 0.05 A).


So the GUI **is actively driving the gripper over the wire today** — orientation
is still a single `yaw`, not yet a quaternion.


### Grip (RESOLVED — first-class uplink feature)


The gripper is **triggered on Windows, executed on Ubuntu** — one pipeline, not
two competing schemes. The Windows GUI emits the grip fields; the Ubuntu RX side
drives the HITBOT (RS485). Both ends are implemented and in sync: Windows
`daa51c1` / `d489964` ↔ Ubuntu `adffffd` / `e265178` ("Support RX gripper params
and settle speed") are the send/receive halves of the same feature.


Semantics that TWIN1 must preserve:


- **Edge-triggered**: `grip_open` / `grip_close` are momentary pulses, acted on
  by the receiver's **rising-edge** detection — send a single `0→1` pulse, do
  **not** hold the bit high. (Ubuntu rising-edge trigger in the main loop.)
- **Software close-latch**: after a successful close the receiver latches closed
  until a successful open unlocks it. The Windows UI can rely on this and stay
  simple.
- **Mutual exclusion**: both bits `=1` at once hits a protection branch
  (ignored + warned). Never raise both simultaneously.
- **Uplink-only**: grip is uplink-only. The downlink carries no gripper state
  today — see the open question in *Downlink*.


## Downlink — `TWIN1R` (Ubuntu → Windows)


```
TWIN1R, t, x, y, z, qx, qy, qz, qw, valid, Fx, Fy, Fz, Tx, Ty, Tz
```


| Field | Meaning |
|---|---|
| `TWIN1R` | version tag (literal) |
| `t` | robot timestamp, seconds |
| `x, y, z` | robot pose, mm |
| `qx, qy, qz, qw` | robot/gripper orientation, scalar-last, normalized |
| `valid` | robot valid flag |
| `Fx, Fy, Fz` | force, **N**, wire-force-**corrected** |
| `Tx, Ty, Tz` | torque, **N·m**, wire-force-corrected |


- The single legacy `yaw` field (Windows parsed it as `roll_deg`, used it to
  rotate F/T from gripper frame → base frame) is **replaced by the full
  quaternion**. The full orientation lets Windows do a correct 3D force-frame
  transform; the old yaw-only `rotateZDeg` was incomplete once the gripper gains
  pitch/roll.
- Orientation source, phased: **(A)** ship the *commanded* pose first (same
  source as the old yaw, zero new deps); **(B)** later switch to the *measured*
  pose from the RTOS reply `[3:12]` block once its semantics are pinned.
- **Open question:** add a gripper-state field to `TWIN1R`? Grip is uplink-only
  today (no state echoed back). To be decided with Ubuntu.


## Conventions


- Quaternion: **scalar-last** `(qx, qy, qz, qw)`, **normalized**. (Matches the
  robot side's internal representation — no conversion needed there.)
- Position: **mm**. Force: **N**. Torque: **N·m** (corrected).
- Optional grip segment is variable-length; absent = "no grip".


## Pen base frame (for the quaternion `R`)


The quaternion encodes a 3×3 rotation `R` whose **columns are the pen's local
body axes expressed in the OpenHaptics device base frame**.


Device base frame (OpenHaptics Touch, right-handed, operator's view):


```
+X → right
+Y → up
+Z → toward the operator (out of the screen)
```


Source matrix: `HD_CURRENT_TRANSFORM`, **column-major** (`m[col*4 + row]`), so


```
R[row][col] = m[col*4 + row]
column 0 (m[0],m[1],m[2])   = pen local X axis in device frame
column 1 (m[4],m[5],m[6])   = pen local Y axis
column 2 (m[8],m[9],m[10])  = pen local Z axis
```


The pen body-axis directions are **not asserted here** — they are what the
alignment test below pins down empirically.


## Pen base → FANUC base


Position remap (no sign flip, pure cyclic permutation):


```
FANUC_X = Win_Z,  FANUC_Y = Win_X,  FANUC_Z = Win_Y


C = [[0,0,1],
     [1,0,0],
     [0,1,0]]          v_fanuc = C · v_win,  det(C) = +1  (rotation, no mirror/handedness flip)
```


Orientation uses the same basis change as a similarity transform:


```
R_fanuc = C · R_win · Cᵀ
```


## Relative-increment semantics (robot side owns the latch)


Mirrors how position is already handled — all latch + frame logic lives on the
robot side; the wire carries stateless absolute quantities.


On pedal `0 → 1`, the robot side latches `R₀_pen` (the pen orientation at that
instant) and `R_base` (robot current orientation). Each tick:


```
ΔR        = R_now · R₀_pen⁻¹            (base-frame increment)
R_target  = (C · ΔR · Cᵀ) · R_base
```


(The exact pre/post multiplication order — base-frame vs body-frame — is pinned
during the alignment test, since the feel differs and empirical is safest.)


Windows sends **absolute** `R_now`; it does **not** pre-compute `ΔR`.


## ⚠️ Force-frame reconciliation (open, resolve at implementation)


Downlink `F`/`T` are **wire-force-corrected**. When Windows applies its
gripper→base force transform (today `rotateZDeg(F, −yaw)` at
`Application.cpp:439`, to be upgraded to a full quaternion rotation), confirm
**which frame the corrected F/T is already in** so the rotation is neither
duplicated nor frame-mismatched. To be settled jointly when wiring it up.


## Alignment test (joint, run once)


Purpose: pin the pen body-axis convention and validate `R_fanuc = C·R·Cᵀ`.


1. Windows holds the pen in each named physical pose, reads the streamed
   `(qx,qy,qz,qw)`, and records it.
2. Robot side computes `C·R·Cᵀ` and checks it matches the expected FANUC-frame
   orientation for that physical pose.
3. From the neutral/flat pose, fix the body-frame zero and the `ΔR`
   multiplication order.


| # | Physical pose | Measured `(qx,qy,qz,qw)` | `C·R·Cᵀ` OK? |
|---|---|---|---|
| 1 | Neutral / pen flat, pointing forward | _(fill in)_ | |
| 2 | Yaw +90° (about device +Y / up) | _(fill in)_ | |
| 3 | Pitch +90° (tip up) | _(fill in)_ | |
| 4 | Roll +90° (about pen long axis) | _(fill in)_ | |


## Migration checklist


**Windows (this app):**
- [ ] Extract scalar-last quaternion from `HD_CURRENT_TRANSFORM` 3×3.
- [ ] `UdpSender` + send site → `TWIN1` format (absolute quaternion; grip stays first-class, edge-triggered, per *Grip*).
- [ ] `UdpReceiver` → parse `TWIN1R` by version tag; rename `roll_deg` → `robot_*`; consume full quaternion for 3D force-frame compensation.
- [ ] Provide pen-frame definition for the alignment test (this doc).


**Robot (Ubuntu):**
- [ ] `fanucXYZYawConverter`: single yaw → full pose (core change).
- [ ] Latch `R₀_pen` / `R_base` on pedal edge; apply `ΔR` + basis transform.
- [ ] Full-orientation limit strategy (replaces the single-yaw ±180° clamp).
- [ ] Emit `TWIN1` / `TWIN1R` by version tag; downlink phase (A) commanded → (B) measured.
- [ ] Joint alignment test.




