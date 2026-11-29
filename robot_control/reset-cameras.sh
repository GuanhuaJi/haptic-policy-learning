#!/usr/bin/env bash
# USB-reset the Intel RealSense cameras to clear a stuck state (e.g. the
# "set_xu ... UVCIOC_CTRL_QUERY Protocol error" or a frozen stream) WITHOUT
# unplugging. Run this before the camera recorder if enumeration fails.
set -euo pipefail

python3 - <<'PY'
import fcntl, os, re, subprocess, sys, time

USBDEVFS_RESET = (ord('U') << 8) | 20
out = subprocess.check_output(["lsusb"]).decode()
targets = []
for line in out.splitlines():
    # Intel RealSense product ids start 0b (0b07=D435, 0b5b/0b5c=D405, ...)
    m = re.match(r"Bus (\d+) Device (\d+): ID 8086:0b", line)
    if m:
        targets.append((m.group(1), m.group(2), line.split("ID ",1)[1]))

if not targets:
    print("No RealSense (8086:0b*) devices found in lsusb.", file=sys.stderr)
    sys.exit(1)

for bus, dev, desc in targets:
    node = f"/dev/bus/usb/{bus}/{dev}"
    try:
        fd = os.open(node, os.O_WRONLY)
        try:
            fcntl.ioctl(fd, USBDEVFS_RESET, 0)
            print(f"reset OK: {node}  ({desc.strip()})")
        finally:
            os.close(fd)
    except PermissionError:
        print(f"PERMISSION DENIED on {node} -- run: sudo ./reset-cameras.sh", file=sys.stderr)
        sys.exit(1)
    except OSError as e:
        print(f"reset failed on {node}: {e}", file=sys.stderr)

time.sleep(3)  # let the devices re-enumerate
print("done; cameras re-enumerated.")
PY
