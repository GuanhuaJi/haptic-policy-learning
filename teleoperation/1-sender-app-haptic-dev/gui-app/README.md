# 1-sender-app-haptic-dev / gui-app — 3D haptic trajectory visualizer

Modern OpenGL viewer that locks the stylus position at startup as origin and draws the live trajectory in 3D, fading older points out over a 2-second window.

C++17. Classes for `Args`, `Trajectory`, `HapticDevice`, `Renderer`, `Application`. Sources split under `src/` (`*.cpp`) and `include/` (`*.hpp`).

## Look

- Dark slate background; subtle grey grid on the XZ plane (millimeter scale, 20 mm step).
- Color-coded axes (X red, Y green, Z blue) extending past the workspace, with letter labels at the tips.
- Trajectory is a smooth anti-aliased line strip in cyan, with per-vertex alpha proportional to `1 − age / 2s`. Old samples fade to invisible and roll out of the ring buffer.
- Stylus head shown as a small yellow cube at the current position.
- HUD: relative position in mm at top-left, key bindings at the bottom.

## Controls

| Action | Key / mouse |
|---|---|
| Rotate camera | Left mouse drag |
| Zoom | Mouse wheel |
| Reset camera | `R` |
| Toggle floor grid | `G` |
| Clear trajectory and re-capture origin | `Space` |
| Re-zero origin at the current stylus position; hold to mark `valid=1` in UDP (foot pedal mapped to this key) | `S` (hold) |
| Quit | `Q` or `Esc`, or close the window |
| Nudge commanded force ±X | `←` / `→` |
| Nudge commanded force ±Y | `↑` / `↓` |
| Nudge commanded force ±Z | `PgUp` / `PgDn` |
| Zero commanded force | `0` |
| Halve / double the nudge step | `[` / `]` |
| **Toggle force output (ON ↔ OFF)** | `F` |
| Toggle virtual floor / wall | `W` |
| Toggle robot gripper-force → base-frame compensation (default OFF; pedal must be held) | `B` |

## Force command and clipping

The servo loop calls `hdSetDoublev(HD_CURRENT_FORCE, …)` every tick with the commanded force vector — but only after `F` has been pressed to enable output. The vector is magnitude-clipped to **3.0 N** (the Touch's datasheet peak is 3.3 N; we cap at 3.0 N as a safety margin) both when the user presses an arrow key (so the HUD shows the actual applied value) and again inside the servo callback as a hard backstop.

Force output starts disabled and is forced back to disabled before `hdDisableDevice` on shutdown. The HUD shows the commanded force, magnitude, current step size, and an "OUTPUT ON / output off" header in red/grey to make the state obvious. Velocity (`HD_CURRENT_VELOCITY`) is read every tick and printed below the position so the response to a step in commanded force is visible immediately.

### Pivot box experiment force tuning

For the pivot box experiment, use the following haptic force-relay tuning as the reference setup:

- `mForceRelayGain = 0.15`
- `kRelaySoftCapN = 2.0`

The current non-pivot-box tuning in code is:

- `mForceRelayGain = 1`
- `kRelaySoftCapN = 1.25`

## Virtual floor / wall

Press `W` to arm a penalty-based virtual floor sitting at `y = 0` (the visible grid plane, in origin-relative coordinates). When the stylus dips below the plane the servo loop adds an upward force `F_y = k · penetration − c · v_y` to whatever the user has commanded with the arrow keys, then the sum is magnitude-clipped against the 3.0 N cap. Defaults: `k = 0.3 N/mm`, `c = 0.003 N·s/mm` — soft enough to be stable at the 1 kHz servo rate, firm enough to feel solid.

The wall has its own enable independent of the master `F` toggle: `F` only gates the manual arrow-key force, while `W` alone is enough to feel the wall. The two terms are summed in the servo loop and the sum is then magnitude-clipped against the 3.0 N cap. The plane is rendered as a translucent quad that turns orange on contact; the HUD line switches between `Wall: off`, `Wall armed`, and `Wall CONTACT`. Pressing Space (which also re-captures the position origin) leaves the wall plane locked to the new origin.

## Run

```powershell
.\1-sender-app-haptic-dev\gui-app\run-gui-app.ps1
```

Optional positional argument: a named device configuration (must match `AdvancedHIDTouchConfig.exe` / `Touch_Setup.exe`):

```powershell
.\1-sender-app-haptic-dev\gui-app\run-gui-app.ps1 'Default Device'
```

The wrapper builds, copies `glut32.dll` next to the exe, then launches it.

## Dataset recorder link

The GUI listens for dataset-recorder episode commands on `127.0.0.1:9100`.
When `3-dataset-recorder` sends a start command, the GUI writes these files in
the recorder's episode folder:

```text
robot_haptic.csv
force_haptic.csv
haptic_events.csv
```

The episode CSVs include `t_wall_ns`, which is on the same wall-clock
nanosecond timeline as the recorder's `t_capture_wall_ns` camera frame
timestamps.

Optional arguments:

```powershell
.\1-sender-app-haptic-dev\gui-app\run-gui-app.ps1 --recorder-control-port 9100
.\1-sender-app-haptic-dev\gui-app\run-gui-app.ps1 --no-recorder-control
```

## Stream samples to a peer over UDP

By default the app streams each tick to `192.168.1.201:9000` as a single ASCII line `t,x,y,z,rz,valid\n` (timestamp seconds; position in mm relative to the captured origin; `rz` degrees from the haptic transform's intrinsic Euler Z, reset to a pedal-relative delta while the operator's foot pedal is held; `valid` is `1` while the foot pedal — mapped to the `S` key — is held, otherwise `0`) — assuming this Windows host is wired to the lab Ethernet at `192.168.1.20`. Override with `--udp-host` / `--udp-port`:

```powershell
.\1-sender-app-haptic-dev\gui-app\run-gui-app.ps1                                   # default: 192.168.1.201:9000
.\1-sender-app-haptic-dev\gui-app\run-gui-app.ps1 --udp-host 10.0.0.5 --udp-port 9001
```

On the receiver (Ubuntu PC) print the stream in a terminal:

```bash
nc -ul 9000              # ncat / netcat-openbsd
# or, line-buffered:
socat -u UDP-RECV:9000 -
```

Quick parse to columns:

```bash
nc -ul 9000 | awk -F, '{printf "t=%-10s x=%-8s y=%-8s z=%-8s roll=%-8s valid=%s\n", $1,$2,$3,$4,$5,$6; fflush()}'
```

UDP is best-effort and connectionless — drops on the wire are silently ignored. If nothing arrives, check that the receiver's firewall allows UDP/9000 (`sudo ufw allow 9000/udp`).

## Layout

```
gui-app/
├── include/
│   ├── Args.hpp           # positional argv parsing
│   ├── HapticDevice.hpp   # RAII over hdInitDevice / scheduler / hdDisableDevice
│   ├── Trajectory.hpp     # ring buffer of (x, y, z, timestamp), compacted view
│   ├── Renderer.hpp       # GL drawing + orbit camera state
│   └── Application.hpp    # wires everything to GLUT callbacks (singleton bridge)
├── src/                    # one .cpp per header, plus main.cpp
├── build/                  # cl object files. Regenerated; gitignored.
├── glut32.dll              # copied next to the exe by the wrapper
├── run-gui-app.ps1
└── README.md
```

Class responsibilities:

- **`Args`** — finds the first non-flag positional argument as the device name.
- **`HapticDevice`** — owns the `HHD` handle and the servo scheduler. The servo callback fills a file-static `ServoSample`; `readLatest()` pulls a snapshot via `hdScheduleSynchronous`. RAII destructor stops the scheduler and disables the device.
- **`Trajectory`** — fixed-capacity ring buffer of `TrajectoryPoint`. `view()` returns an oldest-first compacted `std::vector<TrajectoryPoint>` reference, valid until the next `push()`/`clear()`.
- **`Renderer`** — owns viewport + orbit-camera state. `display()` consumes the current `now` time, an optional head position, and the trajectory view; sets up perspective + lookAt; draws grid, axes, fading trail, head cube, axis labels, and the HUD.
- **`Application`** — singleton that holds the four objects above and dispatches GLUT C-callbacks back to member methods through `sInstance`. Captures the first valid sample as the origin and pushes `(sample - origin)` to the trajectory each tick.

## Prerequisites

Already in place from `0-env/`:

- Visual Studio 2022 with the VC x86/x64 toolchain
- OpenHaptics Developer Edition 3.5.0 at `C:\OpenHaptics\Developer\3.5.0` — supplies `hd.lib`, `hdu.lib`, and the bundled `glut32.lib` / `glut32.dll` plus `GL/glut.h` under `utilities/`.
- 3D Systems Touch Device Drivers 2023.10.11
- Device registered as `Default Device` via `AdvancedHIDTouchConfig.exe` (see `0-env/README.md` Step 10)

## Build details

Compiler invocation (driven by the wrapper):

- `cl /TP /MD /EHsc /std:c++17 /DWIN32 /D_CONSOLE /D_CRT_SECURE_NO_WARNINGS`
- Includes: `gui-app/include`, `$OH_SDK_BASE/include`, `$OH_SDK_BASE/utilities/include`
- Object files land in `gui-app/build/`
- Libs: `hd.lib hdu.lib glut32.lib opengl32.lib glu32.lib` from `$OH_SDK_BASE/lib/X64/Release` and `$OH_SDK_BASE/utilities/lib/X64/Release`

`/MD` matches the OpenHaptics expectation; `/EHsc` is required because the application uses C++ exceptions in `main`.

## Common gotchas

- **Black window with no trajectory** — the device opened, but the first servo sample has not arrived yet, so origin is not captured. Move the stylus or wait a tick.
- **`HD_INVALID_OPERATION` on startup** — another process holds the device. Most often `AdvancedHIDTouchConfig.exe`. Close it, or:
  ```powershell
  Get-Process AdvancedHIDTouchConfig -ErrorAction SilentlyContinue | Stop-Process -Force
  ```
- **`HD_COMM_ERROR`** — no device registered yet; run `AdvancedHIDTouchConfig.exe` (`0-env/README.md` Step 10).
- **`'glut32.dll' was not found`** — the wrapper copies it from the SDK next to the exe on each run. If you ran the binary outside the wrapper, copy it manually from `$OH_SDK_BASE\utilities\lib\X64\Release\`.
