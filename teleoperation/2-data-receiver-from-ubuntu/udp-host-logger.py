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


def append_json_log(output_file, payload):
    with output_file.open("a", encoding="utf-8") as log_file:
        log_file.write(json.dumps(payload, ensure_ascii=False) + "\n")


def start_host_logger():
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    output_file = LOG_DIR / datetime.now().strftime("udp_values_%Y%m%d%H%M%S.jsonl")

    try:
        sock.bind((LISTEN_IP, LISTEN_PORT))
        print(f"Listening for JSON UDP packets on {LISTEN_IP}:{LISTEN_PORT}...")
        print(f"Writing logs to {output_file}")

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

            append_json_log(output_file, payload)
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
