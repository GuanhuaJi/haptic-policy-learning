# 0-env

This directory records the environment setup work for this project.

The current goal is to verify that the Windows development environment required for OpenHaptics-based C++ development is already available and usable before building any project code.

## Current Status

Status: working — HDAPI reads live device values

Verified on: 2026-04-25

## Root Cause Summary

`hdInitDevice` initially failed with `HD_COMM_ERROR` even though Visual Studio, OpenHaptics SDK 3.5.0, and Touch Device Drivers 2023.10.11 were all installed. Two reasons, in order of impact:

1. **No registered device configuration.** HDAPI opens devices by name (default: `Default Device`) registered in the driver. None existed because the right setup tool had not been run.
2. **Wrong setup tool used first.** The connected device is `USB\VID_2988&PID_0304`. Driver package 2023.10.11 ships kernel INFs only for `PID_0301`/`0302`/`0303` (Touch / Geomagic Touch / Touch X), so `Touch_Setup.exe` and `Touch_SmartSetup.exe` cannot register `PID_0304`. `PID_0304` uses the **Advanced HID** path: standard Microsoft `HidUsb` driver plus userspace `PhantomManagerLite.dll`, configured by `AdvancedHIDTouchConfig.exe`. Running that tool from its install directory created the `Default Device` entry, after which `hdInitDevice(HD_DEFAULT_DEVICE)` opens the device cleanly.

Minor secondary issue: the early probe defaulted to a literal `"Default Name"` (a typo) instead of `HD_DEFAULT_DEVICE` (NULL). Fixed in `query-device-capabilities.c` and `monitor-directions.c`.

Host OS: Windowsssss

Result:

- Visual Studio Community 2022 is installed.
- Installation path: `C:\Program Files\Microsoft Visual Studio\2022\Community`
- Version: `17.14.36414.22`

## Step 2. Confirm the Visual C++ toolchain workload

Command:

```powershell
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
& $vswhere -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
```

Result:

- The required Visual C++ x86/x64 toolchain component is installed.

Additional compiler validation command:

```powershell
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
$vsPath = & $vswhere -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath | Select-Object -First 1
$devShellDll = Join-Path $vsPath 'Common7\Tools\Microsoft.VisualStudio.DevShell.dll'
Import-Module $devShellDll
Enter-VsDevShell -VsInstallPath $vsPath -DevCmdArguments '-arch=x64' | Out-Null
cl
```

Result:

- `cl.exe` is available.
- Reported compiler: `Microsoft (R) C/C++ Optimizing Compiler Version 19.44.35215 for x64`

## Step 3. Confirm OpenHaptics SDK installation

Command:

```powershell
$installPath = 'C:\OpenHaptics\Developer\3.5.0'
[PSCustomObject]@{
    InstallPathExists = Test-Path $installPath
    DocsPathExists = Test-Path (Join-Path $installPath 'docs')
    ExamplesPathExists = Test-Path (Join-Path $installPath 'examples')
} | ConvertTo-Json
```

Result:

- OpenHaptics Developer Edition 3.5.0 is installed.
- Install path exists: `C:\OpenHaptics\Developer\3.5.0`
- `docs`, `examples`, `include`, and `lib` directories are present.

Installed package check:

```powershell
$paths = 'HKLM:\Software\Microsoft\Windows\CurrentVersion\Uninstall\*', 'HKLM:\Software\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall\*'
Get-ItemProperty $paths -ErrorAction SilentlyContinue |
    Where-Object { $_.DisplayName -match 'OpenHaptics|Touch Device Driver|Phantom Device Driver|Geomagic Touch' } |
    Select-Object DisplayName, DisplayVersion, Publisher |
    Sort-Object DisplayName
```

Result:

- `OpenHaptics Developer Edition` version `3.5.0.0` is registered in Windows.

## Step 4. Confirm the OH_SDK_BASE environment variable

Command:

```powershell
[PSCustomObject]@{
    Process = [Environment]::GetEnvironmentVariable('OH_SDK_BASE', 'Process')
    User = [Environment]::GetEnvironmentVariable('OH_SDK_BASE', 'User')
    Machine = [Environment]::GetEnvironmentVariable('OH_SDK_BASE', 'Machine')
} | ConvertTo-Json
```

Result:

- `OH_SDK_BASE` is configured at machine scope.
- Value: `C:\OpenHaptics\Developer\3.5.0`
- It was not present in the current terminal process by default.

Command used to activate it in the current terminal session:

```powershell
$env:OH_SDK_BASE = 'C:\OpenHaptics\Developer\3.5.0'
```

Validation command:

```powershell
[PSCustomObject]@{
    CurrentTerminalOH_SDK_BASE = $env:OH_SDK_BASE
    IncludeExists = Test-Path "$env:OH_SDK_BASE\include"
    LibExists = Test-Path "$env:OH_SDK_BASE\lib"
    ExamplesExists = Test-Path "$env:OH_SDK_BASE\examples"
} | ConvertTo-Json
```

Result:

- The current terminal can use the SDK path after setting `OH_SDK_BASE` explicitly.

## Step 5. Confirm example projects are installed

Command:

```powershell
Set-Location 'C:\OpenHaptics\Developer\3.5.0\examples'
Get-ChildItem -Recurse -Include *.sln, *.vcxproj -File |
    Select-Object -First 20 FullName
```

Result:

- Example solution and project files are present.
- Confirmed examples include `ConsoleExamples_VS2017.sln` and multiple `HD` sample projects.

## Step 6. Confirm haptic device driver installation

Command:

```powershell
$paths = 'HKLM:\Software\Microsoft\Windows\CurrentVersion\Uninstall\*', 'HKLM:\Software\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall\*'
Get-ItemProperty $paths -ErrorAction SilentlyContinue |
    Where-Object { $_.DisplayName -match 'OpenHaptics|Touch Device Driver|Phantom Device Driver|Geomagic Touch' } |
    Select-Object DisplayName, DisplayVersion, Publisher |
    Sort-Object DisplayName
```

Result:

- `Touch Device Drivers` version `2023.10.11.1213` is installed.
- Driver files are present under `C:\Program Files\3D Systems\Touch Device Drivers`

Installed directory inspection command:

```powershell
Get-ChildItem 'C:\Program Files\3D Systems\Touch Device Drivers' -Force |
    Select-Object -First 12 Name, PSIsContainer
```

Result:

- The driver installation directory exists and contains driver resources and OpenHaptics demo content.

## Step 7. Check whether a device is currently enumerated by Windows

Command:

```powershell
Get-PnpDevice -PresentOnly -ErrorAction SilentlyContinue |
    Where-Object { $_.FriendlyName -match 'Touch|Geomagic|Phantom' -or $_.InstanceId -match 'VID_' } |
    Select-Object -First 40 Status, Class, FriendlyName, InstanceId |
    ConvertTo-Json -Depth 4
```

Result:

- Multiple HID devices are currently enumerated.
- A USB device with vendor ID `3151` is present.
- This confirms that Windows sees relevant USB HID devices, but it does not yet prove that the intended haptic device is fully connected and ready for use.

## Summary

The Windows development environment is mostly ready for OpenHaptics work.

Verified:

- Visual Studio 2022 is installed.
- The Visual C++ x86/x64 toolchain is installed.
- `cl.exe` is available from the Visual Studio developer shell.
- OpenHaptics Developer Edition 3.5.0 is installed.
- Touch Device Drivers 2023.10.11 are installed.
- `OH_SDK_BASE` is configured at machine scope.
- OpenHaptics example projects are present.

Open item:

- The actual haptic device should still be validated with a vendor diagnostic tool or an OpenHaptics sample application.

## Next Step

Next, build or run a minimal OpenHaptics sample such as `HelloHapticDevice` or `QueryDevice` to confirm runtime access to the installed driver and connected hardware.

## Step 8. Probe direct HDAPI access

Command:

```powershell
.\0-env\run-device-query.ps1
```

Version-only command:

```powershell
.\0-env\run-device-query.ps1 -VersionOnly
```

Current result:

- Build succeeds against the installed HDAPI libraries.
- After registering the device with `AdvancedHIDTouchConfig.exe` (see Step 10), the probe successfully reads live device values:

  ```
  OpenHaptics SDK Version: 3.50.0
  Driver Version:          2023.10.11
  Vendor:                  3D Systems Inc.
  Model:                   Touch
  Serial Number:           24059000186
  Usable Workspace (mm):   [-80, -60, -35, 80, 60, 35]
  Nominal Max Force (N):   3.3
  Nominal Max Stiffness:   0.5
  ```

Build note:

- The wrapper builds with `/MD` to match the OpenHaptics sample requirement for the multithreaded DLL CRT.
- The probe defaults to `HD_DEFAULT_DEVICE` (NULL), which opens the first registered device. Pass a name as the second positional argument to open a specific named configuration.

## Step 9. Monitor up/down/left/right in the terminal

Command:

```powershell
.\0-env\run-direction-monitor.ps1
```

Behavior:

- The program locks the current stylus position as the origin.
- It classifies movement from that origin using the current HDAPI position.
- It prints `up`, `down`, `left`, `right`, or `neutral` to the terminal when the dominant direction changes.
- Press `q` to quit.

Current note:

- The direction monitor and the official `QueryDevice` sample initialize successfully once the device has been registered via `AdvancedHIDTouchConfig.exe` (Step 10).

## Step 10. Register the device with the Advanced HID configuration tool

Background: the connected device reports `USB\VID_2988&PID_0304` with bus-reported description "3D Systems Haptic Device". None of the kernel INFs shipped in `Touch Device Drivers 2023.10.11` list `PID_0304` — they only cover `PID_0301` (Touch), `PID_0302` (Geomagic Touch), and `PID_0303` (Touch X). For `PID_0304`, the device runs over the standard Microsoft HidUsb driver and is configured via the userspace tool `AdvancedHIDTouchConfig.exe` (window title: "Touch Advanced Configuration Tool").

Command:

```powershell
$dir = 'C:\Program Files\3D Systems\Touch Device Drivers'
Start-Process -FilePath (Join-Path $dir 'AdvancedHIDTouchConfig.exe') -WorkingDirectory $dir
```

Working directory must be the install directory because the tool loads QML resources via relative paths.

Result:

- Tool detects the connected device and writes a `Default Device` configuration that HDAPI can resolve via `hdInitDevice(HD_DEFAULT_DEVICE)`.
- Confirmation report shows serial number, model (TOUCH), firmware (`02.00.06.00`), and all option sections (Motor / Geometry / Joint / OpenHaptics / Calibration) passing.