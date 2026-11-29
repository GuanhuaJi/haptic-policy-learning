# Haptic-Robot-Learning

Read live state from a 3D Systems / Geomagic Touch haptic device through the OpenHaptics HDAPI on Windows.

## Layout

| Path                                | Purpose                                                                                                                                                                                       |
| ----------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `0-env/`                            | Environment verification + minimal HDAPI probes (`query-device-capabilities`, `monitor-directions`). See `0-env/README.md`.                                                                   |
| `1-sender-app-haptic-dev/base-app/` | Real-time telemetry viewer (`read-telemetry`). Position / velocity / gimbal / joint / buttons. Sources split under `src/` and `include/`. See `1-sender-app-haptic-dev/base-app/README.md`.   |
| `1-sender-app-haptic-dev/gui-app/`  | 3D OpenGL trajectory visualizer (`haptic-trajectory`). Origin captured at startup; live trail with 5-second alpha fade; orbit camera. C++17. See `1-sender-app-haptic-dev/gui-app/README.md`. |
| `2-data-receiver-from-ubuntu/`      | Windows-side UDP receivers (C++ ImGui live viewer + Python JSONL logger) for the JSON UDP stream forwarded by the Ubuntu bridge. See `2-data-receiver-from-ubuntu/README.md`.                 |
| `docs/`                             | Vendor PDFs, plus operator procedures: [Windows ↔ Ubuntu procedure](./docs/windows-ubuntu-procedure.md), [Robot control procedure](./docs/robot-control-procedure.md).                         |

The dataset recorder lives in `3-dataset-recorder/`. It records the D405 wrist
camera and D435 external camera, then sends local start/stop commands to
`gui-app` so camera videos and robot/haptic CSVs land in the same episode
folder.

## Environment

* Windows 10 / 11

* 3D Systems / Geomagic Touch haptic device on USB (verified with `VID_2988 PID_0304`)

* 3D Systems Touch Device Drivers 2023.10.11 — installs to `C:\Program Files\3D Systems\Touch Device Drivers\`

* OpenHaptics Developer Edition 3.5.0 — installs to `C:\OpenHaptics\Developer\3.5.0\`

* Machine env var `OH_SDK_BASE` = `C:\OpenHaptics\Developer\3.5.0`

## Build prerequisites

* Visual Studio 2022 with the **Desktop development with C++** workload (specifically `Microsoft.VisualStudio.Component.VC.Tools.x86.x64` so `cl.exe` is available).

* The build wrappers use `vswhere.exe` (ships with Visual Studio Installer) to locate the dev shell, so no manual `vcvarsall.bat` setup is needed.

## Device setup (one-time)

The connected device (`PID_0304`) uses the Advanced HID path, not a kernel INF driver. Register it once with:

```powershell
$dir = 'C:\Program Files\3D Systems\Touch Device Drivers'
Start-Process -FilePath (Join-Path $dir 'AdvancedHIDTouchConfig.exe') -WorkingDirectory $dir
```

After it reports `Default Device`, close the tool (it holds the device handle exclusively).

Details and the full chain of evidence are in `0-env/README.md`.

## Quick start

```powershell
# Verify the SDK and read static device capabilities
.\0-env\run-device-query.ps1

# Real-time telemetry dashboard (Press q to quit)
.\1-sender-app-haptic-dev\base-app\run-read-telemetry.ps1
```

## Dataset collection

Start the haptic GUI first so it can receive local recorder commands:

```powershell
.\1-sender-app-haptic-dev\gui-app\run-gui-app.ps1
```

Then start the RealSense recorder in another PowerShell:

```powershell
.\3-dataset-recorder\run-recorder.ps1
```

In the recorder preview window, press `s` to start an episode and `e` to end it.
Each episode is saved under `3-dataset-recorder/dataset/episode_YYYYMMDD-HHMMSS/`
with camera videos, per-frame timestamps, and haptic/robot CSVs written by the
GUI through the local `127.0.0.1:9100` control link.

## Operator procedures

Full step-by-step operator procedures live in `docs/`:

* **[Windows ↔ Ubuntu procedure](./docs/windows-ubuntu-procedure.md)** — SSH setup, USB-local IP, Windows GUI sender, Ubuntu admittance controller, RX/TX signal verification.
* **[Robot control procedure](./docs/robot-control-procedure.md)** — Simulink → RTOS launch flow, manual JOG, impedance-control 30-dim input vector, emergency recovery, boundary-limit tuning.

## License

Internal research code. The OpenHaptics Developer Edition redistribution clause prohibits commercial distribution; respect the OpenHaptics EULA before sharing the SDK or builds linking against it.
