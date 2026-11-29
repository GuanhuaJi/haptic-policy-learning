# Haptic Force Feedback Changes

This note summarizes the current haptic GUI force-feedback changes on the `JGH` branch.

## Goal

Hard contact between the robot and rigid objects produced sharp robot force spikes. The previous linear relay mapping could turn those spikes into sudden haptic force jumps, which felt like the haptic stylus was kicking back. The current changes keep small contact cues readable while reducing hard-contact kickback.

## Current Parameters

| Parameter | Current value | Location | Purpose |
|---|---:|---|---|
| `mForceRelayGain` | `0.08` | `Application.hpp` | Converts robot force delta into linear haptic relay force before shaping. |
| `kHapticRelayDeadbandN` | `0.0 N` | `Application.cpp` | Per-axis relay deadband. Currently disabled. |
| `kRelaySoftCapN` | `4.0 N` | `Application.cpp` | Soft-saturation parameter for relay-force magnitude. |
| `kRelayMagRiseRateNPerS` | `8.0 N/s` | `Application.cpp` | Maximum allowed increase rate for relay-force magnitude. |
| `kRelayMagLimitMaxDtS` | `0.05 s` | `Application.cpp` | Clamps abnormal frame intervals used by the rise-rate limiter. |
| `HapticDevice::kMaxForceN` | `2.0 N` | `HapticDevice.hpp` | Final hard cap for total force sent to the haptic device. |

## Relay Force Pipeline

The robot force/torque packet is received by `UdpReceiver`, optionally filtered, and consumed by the GUI timer loop. On each active pedal press, the robot force at press time is stored as `mRobotF0`, so the operator feels force changes relative to that press-time bias rather than absolute sensor force.

The relay path is:

```text
robot force sample
  -> optional gripper-to-base roll compensation
  -> subtract press-time force bias
  -> FANUC/base to haptic axis remap
  -> linear relay gain
  -> soft saturation
  -> magnitude rise-rate limit
  -> haptic device relay force
  -> final total-force hard cap
```

## Soft Saturation

After the existing linear relay calculation, only the relay magnitude is compressed:

```text
F_soft = Fmax * F_linear / (Fmax + F_linear)
```

The direction is preserved:

```text
relay_soft_vector = relay_linear_vector * (F_soft / F_linear)
```

With the current `Fmax = 4.0 N`, small forces remain close to the original linear mapping, while large spikes are compressed smoothly before they reach the haptic device.

## Magnitude Rise-Rate Limit

After soft saturation, only increases in relay-force magnitude are rate-limited. Decreases are immediate, so the contact cue releases without feeling sticky.

```text
if target_mag > previous_limited_mag:
    output_mag = min(target_mag, previous_limited_mag + rise_rate * dt)
else:
    output_mag = target_mag
```

The current rise rate is `8.0 N/s`. The limiter resets on a fresh pedal press and when the robot target/force stream is not fresh.

## Final Haptic Hard Cap

The final total haptic output force is clipped in the servo callback before `hdSetDoublev(HD_CURRENT_FORCE, ...)`.

The current final cap is:

```text
HapticDevice::kMaxForceN = 2.0 N
```

This cap applies to the sum of manual force, attractor/spring force, and relay force.

## Force Debug Logging

The force debug CSV now logs every active GUI timer tick instead of only once every 250 ms. This gives higher-resolution data for tuning contact-response parameters.

New columns:

```text
debug_index
debug_dt
```

Important columns for tuning:

```text
robot_raw_mag
robot_used_mag
robot_delta_mag
relay_force_mag
haptic_applied_mag
```

Console force-debug printing is still throttled to roughly 250 ms so the terminal remains readable.

## Automatic Plot Generation

`run-gui-app.ps1` now attempts to generate a force-debug plot after the GUI exits. The plot script is:

```text
1-sender-app-haptic-dev/gui-app/scripts/plot-force-debug.py
```

It generates a `*-plot.png` next to the latest `force-debug-*.csv`, focusing on force magnitudes and gate states rather than per-axis components.
