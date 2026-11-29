# Windows Setup Guide

This guide explains how to use a Windows PC as the final logging machine in this UDP flow:

`192.168.1.100 -> 192.168.1.201 -> Windows`

- `192.168.1.100` sends the original binary UDP packet with 24 double values.
- `192.168.1.201` runs the Linux bridge script and forwards the data as JSON.
- Windows receives the JSON packet and writes it to a log file.

## 1. What Runs Where

Linux machine (`192.168.1.201`):

- Run `1-UDP_Receiver.py`
- This script receives the raw UDP packet and forwards JSON to Windows.

Windows machine:

- Create and run a Python file based on `2-UDP_Host_Logger.py`
- This scripat receives JSON and saves logs under:

`C:\Users\user\Desktop\Research\Haptic-Robot-Learning\2-data-receiver-from-ubuntu\log`

## 2. Requirements on Windows

- Python 3 installed
- Windows Firewall allows inbound UDP on port `57500`
- The folder below exists or can be created by Python:

`C:\Users\user\Desktop\Research\Haptic-Robot-Learning\2-data-receiver-from-ubuntu\log`

## Port reservation gotcha on Windows (WSAEACCES / 10013)

Windows reserves UDP port ranges for WinNAT and Hyper-V at boot. Binding to a port inside a reservation fails with `WSAEACCES (10013)` even when nothing else is listening — a confusing "access denied on a port nobody owns" symptom. Both `57700` (used in earlier revisions of `config.hpp` / `udp-host-logger.py`) and `57832` (used in earlier revisions of this guide) fall inside Hyper-V's `57684–57883` block, so neither can be bound on a host that has WSL or Hyper-V enabled.

We standardised on **`57500`** because it sits outside every reservation on this host. Before changing the port, list the current reservations:

```powershell
netsh int ipv4 show excludedportrange protocol=udp
netsh int ipv4 show dynamicport udp     # default starts at 49152
```

When picking a new port, make sure it is:

- Not inside any row returned by `excludedportrange`.
- Below the dynamic port range start (default `49152`) so it cannot be grabbed transiently by an outbound socket — or, if you need a port inside the dynamic range, that the specific number is not reserved.
- `>= 1024` so non-admin processes can bind it.

The C++ receiver (`include/config.hpp`), the Python logger (`udp-host-logger.py`), the test plotter (`test/udp-host-plot.py`), the Linux-side bridge's destination port, and the Windows firewall rule must all agree on the same number. If a specific port is mandatory and it lands inside a reservation, the alternative is to shrink the WinNAT/Hyper-V dynamic port range — but that affects the whole machine and persists across reboots, so prefer moving the listener instead.

## 3. Create the Windows Logger Script

On the Windows PC, create a file named `2-UDP_Host_Logger.py` and paste the following code:

```python
import json
import socket
import time
from datetime import datetime
from pathlib import Path


# --- Configuration ---
LISTEN_IP = "0.0.0.0"
LISTEN_PORT = 57500
LOG_DIR = Path(r"C:\Users\user\Desktop\Research\Haptic-Robot-Learning\2-data-receiver-from-ubuntu\log")
VALUE_COUNT = 24
PRINT_INTERVAL_SECONDS = 1.0


def append_json_log(payload):
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    file_name = datetime.now().strftime("udp_values_%Y%m%d.jsonl")
    output_file = LOG_DIR / file_name

    with output_file.open("a", encoding="utf-8") as log_file:
        log_file.write(json.dumps(payload, ensure_ascii=False) + "\n")

    return output_file


def start_host_logger():
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    try:
        sock.bind((LISTEN_IP, LISTEN_PORT))
        print(f"Listening for JSON UDP packets on {LISTEN_IP}:{LISTEN_PORT}...")
        print(f"Writing logs to {LOG_DIR}")

        last_print_time = 0.0

        while True:
            data, addr = sock.recvfrom(65535)
            sender_ip, sender_port = addr

            try:
                payload = json.loads(data.decode("utf-8"))
            except json.JSONDecodeError as error:
                print(f"Ignored invalid JSON packet from {sender_ip}:{sender_port}: {error}")
                continue

            values = payload.get("values")
            if not isinstance(values, list) or len(values) != VALUE_COUNT:
                print(
                    f"Ignored packet from {sender_ip}:{sender_port} because it does not contain "
                    f"{VALUE_COUNT} values."
                )
                continue

            output_file = append_json_log(payload)
            formatted_numbers = [f"{num:.4f}" for num in values[:6]]
            print(
                f"Logged {VALUE_COUNT} values from {sender_ip}:{sender_port} to {output_file} "
                f"| First 6 values: {formatted_numbers}"
            )

            current_time = time.time()
            if current_time - last_print_time >= PRINT_INTERVAL_SECONDS:
                last_print_time = current_time

    except KeyboardInterrupt:
        print("\nStopping host logger.")
    except Exception as error:
        print(f"An error occurred: {error}")
    finally:
        sock.close()
        print("Socket closed.")


if __name__ == "__main__":
    start_host_logger()
```

## 4. Run the Windows Logger

Open PowerShell in the folder containing `2-UDP_Host_Logger.py` and run:

```powershell
python 2-UDP_Host_Logger.py
```

If everything is ready, you should see:

```text
Listening for JSON UDP packets on 0.0.0.0:57500...
Writing logs to C:\Users\user\Desktop\Research\Haptic-Robot-Learning\2-data-receiver-from-ubuntu\log
```

When packets arrive, the terminal should print lines like this:

```text
Logged 24 values from 192.168.1.201:xxxxx to C:\Users\user\Desktop\Research\Haptic-Robot-Learning\2-data-receiver-from-ubuntu\log\udp_values_YYYYMMDD.jsonl | First 6 values: ['0.4708', '0.0013', '0.1798', '1.0000', '0.0039', '0.0036']
```

## 5. Configure the Linux Bridge

In `1-UDP_Receiver.py` on the Linux machine, set this value to the Windows IP address:

```python
HOST_PC_IP = "192.168.1.200"
```

Replace `192.168.1.200` with the real IP address of your Windows PC.

Then start the Linux bridge:

```bash
source .venv/bin/activate
python 1-UDP_Receiver.py
```

## 6. Start the Linux Bridge from Windows Through SSH

You can control the Linux machine from Windows by SSH.

Example PowerShell command:

```powershell
ssh msc@192.168.1.201 "cd /home/msc/Desktop/FANUC85_Control && source .venv/bin/activate && python 1-UDP_Receiver.py"
```

This does not move UDP reception to Windows.
It only starts the receiver on the Linux machine remotely.

## 7. Troubleshooting

If no log file is created:

- Confirm `2-UDP_Host_Logger.py` is running on the Windows machine, not on Linux
- Confirm `HOST_PC_IP` in `1-UDP_Receiver.py` matches the Windows IP address
- Confirm Windows Firewall allows UDP `57500`
- Confirm the Linux machine is actually receiving packets from `192.168.1.100`
- Confirm no other process is already using UDP port `57500` on Windows

If the Linux test script works but forwarding does not:

- Stop `UDP_Receive_test.py` before starting `1-UDP_Receiver.py`
- Both scripts use UDP port `57831`, so they cannot run at the same time

## 8. Output Format

The logger writes one JSON object per line in a `.jsonl` file.

Each record contains:

- `timestamp`
- `sender_ip`
- `sender_port`
- `value_count`
- `values`

The `values` field contains all 24 floating-point numbers.