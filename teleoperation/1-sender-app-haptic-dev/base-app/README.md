# 1-sender-app-haptic-dev / base-app — Real-time HDAPI telemetry viewer

Reference application for this project. Streams live telemetry from the connected haptic device (verified on a 3D Systems Touch, USB `VID_2988 PID_0304`).

## What it shows

Default mode is an in-place dashboard refreshed every ~50 ms:

```
== Haptic Telemetry ==
Frame : 123        (Press q to quit)

Position (mm)    x=  +0.00   y= -65.51   z= -88.11
Velocity (mm/s)  x=   +0.0   y=   +0.0   z=   +0.0
Gimbal   (rad)   r=  +0.000  p=  +0.800  y=  -2.200
Joint    (rad)   q1= +0.000  q2= +0.270  q3= -0.370
Buttons          0x0   B1:off  B2:off
```

Fields:

| Field | HDAPI source | Unit |
|---|---|---|
| Position | `HD_CURRENT_POSITION` | mm |
| Velocity | `HD_CURRENT_VELOCITY` | mm/s |
| Gimbal angles (roll, pitch, yaw of stylus) | `HD_CURRENT_GIMBAL_ANGLES` | rad |
| Joint angles (q1, q2, q3 of base arm) | `HD_CURRENT_JOINT_ANGLES` | rad |
| Buttons (bitmask + decoded B1 / B2) | `HD_CURRENT_BUTTONS` | bitmask |

The dashboard uses ANSI cursor escapes; `ENABLE_VIRTUAL_TERMINAL_PROCESSING` is enabled at startup so it works in modern Windows consoles (Windows Terminal, PowerShell 7, Windows 10+ cmd, conhost).

## Layout

```
base-app/
├── include/
│   ├── args.h           # argv helpers (resolve_device_name, resolve_frame_count)
│   ├── telemetry.h      # TelemetrySample + servo/copy callback declarations
│   └── dashboard.h      # console renderers + VT setup
├── src/
│   ├── args.c
│   ├── telemetry.c      # gServoSample (file-static) + the two HDAPI callbacks
│   ├── dashboard.c      # enable_vt_processing, print_dashboard, print_log_line
│   └── main.c           # argument parsing, hdInit, scheduler, loop, cleanup
├── build/               # cl object files (.obj). Regenerated; gitignored.
├── run-read-telemetry.ps1
└── README.md
```

The split is functional, not arbitrary:

- **args** has zero HDAPI dependencies; it is pure argv parsing.
- **telemetry** owns the file-static `gServoSample` and the two scheduler callbacks. No code outside this translation unit can touch the shared state.
- **dashboard** is the only thing that knows about ANSI escapes and `printf` formatting.
- **main** is the orchestrator: it calls into the other three modules but does not duplicate their logic.

## Prerequisites

Already in place from `0-env/`:

- Visual Studio 2022 with the VC x86/x64 toolchain
- OpenHaptics Developer Edition 3.5.0 at `C:\OpenHaptics\Developer\3.5.0` (`OH_SDK_BASE` machine env var set)
- 3D Systems Touch Device Drivers 2023.10.11
- Device registered as `Default Device` via `AdvancedHIDTouchConfig.exe` (see `0-env/README.md` Step 10)

## Build & run (recommended)

```powershell
.\1-sender-app-haptic-dev\base-app\run-read-telemetry.ps1
```

The wrapper:

1. Resolves `OH_SDK_BASE` (process → machine env → fallback to `C:\OpenHaptics\Developer\3.5.0`).
2. Invokes `vswhere` to find Visual Studio, then `Enter-VsDevShell -DevCmdArguments '-arch=x64'`.
3. Globs every `*.c` under `base-app/src/` and compiles them with `cl /TC /MD /DWIN32 /D_CONSOLE`, with includes from `base-app/include`, `$OH_SDK_BASE\include`, and `$OH_SDK_BASE\utilities\include`. `.obj` files land in `base-app/build/`.
4. Links against `hd.lib` and `hdu.lib` from `$OH_SDK_BASE\lib\X64\Release` and `$OH_SDK_BASE\utilities\lib\X64\Release`.
5. Runs the resulting `base-app/read-telemetry.exe`, forwarding any extra arguments.

Press `q` or `Esc` to quit. The program calls `hdStopScheduler`, `hdUnschedule`, and `hdDisableDevice` on exit.

## Modes

### Dashboard mode (default)

```powershell
.\1-sender-app-haptic-dev\base-app\run-read-telemetry.ps1
```

In-place 8-line dashboard, refreshed every ~50 ms.

### Log mode (fixed-count, line-per-frame)

Useful for piping or saving to a file.

```powershell
# Print 100 lines and exit:
.\1-sender-app-haptic-dev\base-app\run-read-telemetry.ps1 --frames 100

# Capture to a CSV-friendly text log:
.\1-sender-app-haptic-dev\base-app\run-read-telemetry.ps1 --frames 1000 | Tee-Object -FilePath telemetry.log
```

Both `--frames N` and `-n N` are accepted.

### Specific named device

If multiple device configurations exist, pass the name as a positional argument (must match the name shown in `AdvancedHIDTouchConfig.exe` / `Touch_Setup.exe`):

```powershell
.\1-sender-app-haptic-dev\base-app\run-read-telemetry.ps1 'Default Device'
.\1-sender-app-haptic-dev\base-app\run-read-telemetry.ps1 'Default Device' --frames 50
```

If omitted, the program calls `hdInitDevice(HD_DEFAULT_DEVICE)` (i.e. `NULL`), which opens the first registered device.

## Manual build (without the wrapper)

From a Visual Studio x64 developer prompt:

```powershell
$env:OH_SDK_BASE = 'C:\OpenHaptics\Developer\3.5.0'
$root = '.\1-sender-app-haptic-dev\base-app'
cl /nologo /TC /MD /DWIN32 /D_CONSOLE `
   /I"$root\include" `
   /I"$env:OH_SDK_BASE\include" `
   /I"$env:OH_SDK_BASE\utilities\include" `
   "/Fo$root\build\\" `
   $root\src\*.c `
   /link `
   /LIBPATH:"$env:OH_SDK_BASE\lib\X64\Release" `
   /LIBPATH:"$env:OH_SDK_BASE\utilities\lib\X64\Release" `
   hd.lib hdu.lib `
   /OUT:"$root\read-telemetry.exe"
& "$root\read-telemetry.exe"
```

`/MD` is required to match the OpenHaptics sample expectation of the multithreaded DLL CRT.

## How it works

```
hdInitDevice(NULL)                   # opens "Default Device"
hdScheduleAsynchronous(servo, ..., HD_MAX_SCHEDULER_PRIORITY)
hdStartScheduler()
loop:
    hdScheduleSynchronous(copy, &snapshot, HD_MIN_SCHEDULER_PRIORITY)
    render dashboard or log line
    Sleep(50)
hdStopScheduler / hdUnschedule / hdDisableDevice
```

The asynchronous servo callback runs at servo-loop rate (~1 kHz) and pulls fresh values from the device inside `hdBeginFrame` / `hdEndFrame`. The main loop just copies the latest snapshot via a low-priority synchronous callback — the OpenHaptics-recommended pattern from `examples/HD/console/QueryDevice/QueryDevice.c`.

## Common gotchas

- **`hdStartScheduler` fails with `HD_INVALID_OPERATION` ("Failed to start the scheduler")**  
  Another process is holding the device. The usual offender is `AdvancedHIDTouchConfig.exe` left open after device registration. Close it, or:
  ```powershell
  Get-Process AdvancedHIDTouchConfig -ErrorAction SilentlyContinue | Stop-Process -Force
  ```

- **`HD_COMM_ERROR` ("Communication Error: Check the device connection and configuration")**  
  No device is registered yet. Run `AdvancedHIDTouchConfig.exe` from `C:\Program Files\3D Systems\Touch Device Drivers\` to register `Default Device`. See `0-env/README.md` Step 10.

- **`'vswhere.exe' is not recognized as an internal or external command`**  
  Harmless. It is printed to stderr by `Enter-VsDevShell` itself; the build still uses the full vswhere path internally and succeeds.

- **Dashboard renders raw escape sequences (e.g. `^[[8A`) instead of repositioning the cursor**  
  The console does not support virtual terminal sequences. Use Windows Terminal or PowerShell 7 — or fall back to log mode (`--frames N`), which uses plain newlines.
