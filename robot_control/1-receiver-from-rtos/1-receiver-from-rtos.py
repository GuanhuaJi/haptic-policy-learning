import argparse
import json
import socket
import struct
import time
from datetime import datetime


DOUBLE_SIZE_BYTES = struct.calcsize("<d")
PRINT_INTERVAL_SECONDS = 1.0


def build_payload(values, sender_ip, sender_port):
    return {
        "timestamp": datetime.utcnow().isoformat(timespec="milliseconds") + "Z",
        "sender_ip": sender_ip,
        "sender_port": sender_port,
        "value_count": len(values),
        "values": list(values),
    }


def send_json_payload(sock, payload, host_pc_ip, host_pc_port):
    message = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    sock.sendto(message, (host_pc_ip, host_pc_port))


def unpack_and_pad_values(data, target_value_count):
    if not data or len(data) % DOUBLE_SIZE_BYTES != 0:
        return None

    received_value_count = len(data) // DOUBLE_SIZE_BYTES
    if received_value_count > target_value_count:
        return None

    unpacked_values = struct.unpack(f"<{received_value_count}d", data)
    padding_count = target_value_count - received_value_count
    return unpacked_values + (0.0,) * padding_count


def parse_args():
    parser = argparse.ArgumentParser(
        description="Receive raw UDP doubles and forward them as JSON."
    )
    parser.add_argument("--local-ip", required=True)
    parser.add_argument("--local-port", required=True, type=int)
    parser.add_argument("--server-ip", required=True)
    parser.add_argument("--server-port", required=True, type=int)
    parser.add_argument("--host-pc-ip", required=True)
    parser.add_argument("--host-pc-port", required=True, type=int)
    parser.add_argument("--target-value-count", type=int, default=30)
    return parser.parse_args()


def start_udp_receiver(config):
    receive_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    forward_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    max_packet_bytes = config.target_value_count * DOUBLE_SIZE_BYTES

    try:
        receive_sock.bind((config.local_ip, config.local_port))
        print(f"Listening for UDP packets on {config.local_ip}:{config.local_port}...")
        print(
            f"Forwarding JSON packets to {config.host_pc_ip}:{config.host_pc_port}..."
        )

        last_print_time = 0.0

        while True:
            data, addr = receive_sock.recvfrom(1024)
            sender_ip, sender_port = addr

            if sender_ip != config.server_ip or sender_port != config.server_port:
                continue

            if len(data) > max_packet_bytes:
                continue

            unpacked_doubles = unpack_and_pad_values(data, config.target_value_count)
            if unpacked_doubles is None:
                continue

            payload = build_payload(unpacked_doubles, sender_ip, sender_port)
            send_json_payload(
                forward_sock,
                payload,
                config.host_pc_ip,
                config.host_pc_port,
            )

            current_time = time.time()
            if current_time - last_print_time >= PRINT_INTERVAL_SECONDS:
                first_six_numbers = unpacked_doubles[:6]
                formatted_numbers = [f"{num:.4f}" for num in first_six_numbers]
                print(f"First 6 values: {formatted_numbers}")
                print(
                    f"Forwarded {len(unpacked_doubles)} values to "
                    f"{config.host_pc_ip}:{config.host_pc_port}"
                )
                last_print_time = current_time

    except KeyboardInterrupt:
        print("\nStopping UDP receiver.")
    except Exception as error:
        print(f"An error occurred: {error}")
    finally:
        receive_sock.close()
        forward_sock.close()
        print("Sockets closed.")


if __name__ == "__main__":
    start_udp_receiver(parse_args())