# 2-data-receiver-from-ubuntu

Windows-side UDP receivers for the haptic data flow:
`192.168.1.100 -> 192.168.1.201 (Linux bridge) -> Windows`.
The Linux bridge forwards a JSON packet with 24 doubles to UDP port `57500`.

## Files

- `src/`, `include/`, `CMakeLists.txt` — C++ ImGui/ImPlot live viewer
  (`udp_host_plot.exe`). Receives JSON UDP and plots the 24 values in real time.
- `udp-host-logger.py` — Python logger. Receives the same JSON UDP and appends
  each packet as one line to `log/udp_values_YYYYMMDD.jsonl`.
- `build.ps1` — Configure + build the C++ viewer with CMake + MinGW.
- `run.ps1` — Launch the built viewer.
- `WINDOWS_SETUP.md` — Full network / firewall / port-reservation setup notes.
- `test/` — Standalone Python plotter for sanity-checking the UDP stream.
- `build/`, `log/`, `imgui.ini` — Generated at build/run time.

## Run

C++ live viewer:

```powershell
.\build.ps1
.\run.ps1
```

Python logger (writes JSONL into `log/`):

```powershell
python .\udp-host-logger.py
```

Both listen on UDP `0.0.0.0:57500`. Allow that port through Windows Firewall
and only run one receiver at a time. See `WINDOWS_SETUP.md` for the Linux
bridge side and the port-reservation gotcha (WinNAT / Hyper-V).

## Local USB network IP

This machine currently uses:

- Wi-Fi for internet access (`10.44.193.138`, default gateway present)
- USB Ethernet for the isolated local robot link (`192.168.1.20/24`, no default gateway)

To force the ASIX USB Ethernet adapter back to `192.168.1.20/24`, run PowerShell
and execute:

```powershell
.\ensure-usb-local-ip.ps1
```

The script will prompt for Administrator privileges automatically through UAC.

To keep watching for reconnects and re-apply the address whenever the USB
adapter comes back:

```powershell
.\ensure-usb-local-ip.ps1 -Watch
```

To register that watcher as an automatic Scheduled Task at logon:

```powershell
.\ensure-usb-local-ip.ps1 -RegisterTask
```

That registration path also self-elevates through UAC.
