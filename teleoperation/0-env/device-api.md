# Device API

This note captures the device-facing API surface that is already available from the installed OpenHaptics environment.

## Primary Entry Point

The low-level device API is HDAPI.

Main umbrella header:

```c
#include <HD/hd.h>
```

This header pulls in the device and scheduler interfaces.

## Core Device Lifecycle Calls

The main low-level functions are declared in `HD/hdDevice.h`.

```c
HHD hdInitDevice(HDstring pConfigName);
void hdMakeCurrentDevice(HHD hHD);
void hdDisableDevice(HHD hHD);
HHD hdGetCurrentDevice();
void hdBeginFrame(HHD hHD);
void hdEndFrame(HHD hHD);
HDErrorInfo hdGetError();
HDstring hdGetErrorString(HDerror errorCode);
```

These cover:

- opening a device connection
- making a device current
- entering and leaving a frame
- retrieving errors
- shutting the device down

## Core Query Calls

The same header exposes the generic getters used to retrieve live device state and device properties.

```c
void hdGetBooleanv(HDenum pname, HDboolean *params);
void hdGetIntegerv(HDenum pname, HDint *params);
void hdGetFloatv(HDenum pname, HDfloat *params);
void hdGetDoublev(HDenum pname, HDdouble *params);
void hdGetLongv(HDenum pname, HDlong *params);
HDstring hdGetString(HDenum pname);
```

## Relevant Query Constants Confirmed In This Environment

From `HD/hdDefines.h`, the following constants are available for device discovery and capability inspection:

```c
#define HD_CURRENT_BUTTONS             0x2000
#define HD_CURRENT_POSITION            0x2050
#define HD_DEVICE_MODEL_TYPE           0x2501
#define HD_DEVICE_VENDOR               0x2503
#define HD_DEVICE_SERIAL_NUMBER        0x2504
#define HD_USABLE_WORKSPACE_DIMENSIONS 0x2551
#define HD_NOMINAL_MAX_STIFFNESS       0x2602
#define HD_NOMINAL_MAX_FORCE           0x2603
#define HD_DEVICE_BUTTON_1             (1 << 0)
#define HD_DEFAULT_DEVICE              NULL
```

These are enough to query:

- current stylus button state
- current end-effector position
- vendor and model identity
- serial number
- usable workspace size
- nominal force and stiffness limits

## Scheduler Calls Used Around Device Access

The installed `QueryDevice` sample uses the scheduler layer around low-level device access.

Observed call sequence:

```c
HHD hHD = hdInitDevice(HD_DEFAULT_DEVICE);
hUpdateHandle = hdScheduleAsynchronous(updateDeviceCallback, 0, HD_MAX_SCHEDULER_PRIORITY);
hdStartScheduler();
hdScheduleSynchronous(copyDeviceDataCallback, &currentData, HD_MIN_SCHEDULER_PRIORITY);
hdStopScheduler();
hdUnschedule(hUpdateHandle);
hdDisableDevice(hHD);
```

Within the callback, the device state is read like this:

```c
hdBeginFrame(hdGetCurrentDevice());
hdGetIntegerv(HD_CURRENT_BUTTONS, &nButtons);
hdGetDoublev(HD_CURRENT_POSITION, gServoDeviceData.m_devicePosition);
gServoDeviceData.m_error = hdGetError();
hdEndFrame(hdGetCurrentDevice());
```

## What We Can Retrieve Next

From the current environment, the next practical step is to build a minimal sample or custom probe that calls:

- `hdInitDevice(HD_DEFAULT_DEVICE)`
- `hdGetString(HD_DEVICE_VENDOR)`
- `hdGetString(HD_DEVICE_MODEL_TYPE)`
- `hdGetString(HD_DEVICE_SERIAL_NUMBER)`
- `hdGetDoublev(HD_USABLE_WORKSPACE_DIMENSIONS, ...)`
- `hdGetDoublev(HD_NOMINAL_MAX_FORCE, ...)`
- `hdGetDoublev(HD_NOMINAL_MAX_STIFFNESS, ...)`

That will move this work from static API availability to actual runtime device interrogation.

## Minimal Runtime Probe In This Repository

This repository now includes a small probe program:

```text
0-env/query-device-capabilities.c
```

Build command from a Visual Studio developer shell:

```powershell
$env:OH_SDK_BASE = 'C:\OpenHaptics\Developer\3.5.0'
cl /nologo /TC /MD /DWIN32 /D_CONSOLE /I"$env:OH_SDK_BASE\include" 0-env\query-device-capabilities.c /link /LIBPATH:"$env:OH_SDK_BASE\lib\X64\Release" hd.lib /OUT:0-env\query-device-capabilities.exe
```

The probe prints:

- vendor
- model
- serial number
- usable workspace dimensions
- nominal max force
- nominal max stiffness

Wrapper command for this repository:

```powershell
.\0-env\run-device-query.ps1
```

Version-only command that does not attempt device initialization:

```powershell
.\0-env\run-device-query.ps1 -VersionOnly
```

Current observed runtime status:

- Build succeeds.
- After registering the device via `AdvancedHIDTouchConfig.exe`, the probe successfully reads vendor `3D Systems Inc.`, model `Touch`, serial `24059000186`, workspace `[-80,-60,-35,80,60,35]` mm, max force `3.3 N`, max stiffness `0.5`.
- The version-only path returns `OpenHaptics SDK Version: 3.50.0`.

The wrapper uses the same key assumptions as the installed sample projects:

- `WIN32`
- `_CONSOLE`
- `/MD` for the multithreaded DLL CRT

## Direction Monitor

This repository also includes a simple terminal direction monitor:

```text
0-env/monitor-directions.c
```

Run it with:

```powershell
.\0-env\run-direction-monitor.ps1
```

It uses `HD_CURRENT_POSITION` and classifies the dominant `x/y` motion relative to the startup origin into:

- `up`
- `down`
- `left`
- `right`
- `neutral`

Current status:

- After registering the device via `AdvancedHIDTouchConfig.exe`, both the direction monitor and the official `QueryDevice` sample initialize and run.
- The connected device is `USB\VID_2988&PID_0304` ("3D Systems Haptic Device"). PID_0304 is not covered by the kernel INFs shipped in `Touch Device Drivers 2023.10.11`; it uses the Advanced HID path with the standard Microsoft `HidUsb` driver plus the userspace `PhantomManagerLite.dll`.