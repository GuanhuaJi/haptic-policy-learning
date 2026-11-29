import argparse
import csv
import socket
from datetime import datetime
from pathlib import Path


BUFFER_SIZE = 2048
DEFAULT_LOG_DIR = Path(__file__).resolve().parents[1] / "log"


def build_log_file_path(log_dir):
    timestamp = datetime.now().strftime("%y%m%d-%H%M%S")
    return log_dir / f"xyzroll-{timestamp}.csv"


def initialize_log_file(log_file_path):
    with log_file_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(
            [
                "packet_index",
                "received_at",
                "sender_ip",
                "sender_port",
                "raw",
                "t_sec",
                "x_mm",
                "y_mm",
                "z_mm",
                "roll_deg",
                "valid",
            ]
        )


def append_log_row(log_file_path, packet_index, received_at, sender_ip, sender_port, raw, parsed):
    with log_file_path.open("a", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(
            [
                packet_index,
                received_at,
                sender_ip,
                sender_port,
                raw,
                parsed["t_sec"],
                parsed["x_mm"],
                parsed["y_mm"],
                parsed["z_mm"],
                parsed["roll_deg"],
                parsed["valid"],
            ]
        )


def parse_ascii_payload(message):
    parts = [part.strip() for part in message.split(",")]
    if len(parts) != 6:
        raise ValueError(
            f"expected 6 comma-separated values, got {len(parts)}: {message!r}"
        )

    t_sec, x_mm, y_mm, z_mm, roll_deg, valid = (float(part) for part in parts)
    return {
        "t_sec": t_sec,
        "x_mm": x_mm,
        "y_mm": y_mm,
        "z_mm": z_mm,
        "roll_deg": roll_deg,
        "valid": int(valid),
    }



def parse_args():
    parser = argparse.ArgumentParser(
        description="Receive UDP packets from Windows and log them to CSV."
    )
    parser.add_argument("--bind-ip", required=True)
    parser.add_argument("--bind-port", required=True, type=int)
    parser.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR)
    return parser.parse_args()


def start_receiver(config):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    config.log_dir.mkdir(exist_ok=True)

    log_file_path = build_log_file_path(config.log_dir)
    initialize_log_file(log_file_path)

    try:
        sock.bind((config.bind_ip, config.bind_port))
        print(f"Listening for UDP packets on {config.bind_ip}:{config.bind_port}")
        print("Expected payload format: t_sec,x_mm,y_mm,z_mm,roll_deg,valid\\n")
        print(f"Logging CSV to {log_file_path}")
        print("Press Ctrl+C to stop.\n")

        packet_count = 0

        while True:
            data, addr = sock.recvfrom(BUFFER_SIZE)
            packet_count += 1
            sender_ip, sender_port = addr

            try:
                message = data.decode("utf-8").strip()
                parsed = parse_ascii_payload(message)
                timestamp = datetime.now().isoformat(timespec="milliseconds")
                append_log_row(
                    log_file_path,
                    packet_count,
                    timestamp,
                    sender_ip,
                    sender_port,
                    message,
                    parsed,
                )

                print(
                    f"[{timestamp}] packet={packet_count} from {sender_ip}:{sender_port}"
                )
                print(f"  raw   : {message}")
                print(
                    "  value : "
                    f"t={parsed['t_sec']:.6f} s, "
                    f"x={parsed['x_mm']:.3f} mm, "
                    f"y={parsed['y_mm']:.3f} mm, "
                    f"z={parsed['z_mm']:.3f} mm, "
                    f"roll={parsed['roll_deg']:.6f} deg, "
                    f"valid={parsed['valid']}"
                )
            except UnicodeDecodeError as error:
                print(
                    f"packet={packet_count} from {sender_ip}:{sender_port} decode error: {error}"
                )
            except ValueError as error:
                print(
                    f"packet={packet_count} from {sender_ip}:{sender_port} parse error: {error}"
                )

    except KeyboardInterrupt:
        print("\nStopping UDP receiver.")
    finally:
        sock.close()
        print("Socket closed.")


if __name__ == "__main__":
    start_receiver(parse_args())