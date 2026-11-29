import argparse
import socket
import struct
import time

from fanucController import FANUCController


DOUBLE_SIZE_BYTES = struct.calcsize("<d")

# RTOS -> Ubuntu packet layout (matches UDP_Receive_test.py):
#   [0:6]   joint positions (deg)
#   [6:12]  joint velocities (deg/s)
#   [12:18] force/torque readings (Fx, Fy, Fz, Tx, Ty, Tz)
RECEIVED_VALUE_COUNT = 18
RECEIVED_FORMAT = f"<{RECEIVED_VALUE_COUNT}d"
RECEIVED_BYTES = struct.calcsize(RECEIVED_FORMAT)

# Ubuntu -> RTOS command: 6 joint angles in degrees
JOINT_COUNT = 6
SEND_FORMAT = f"<{JOINT_COUNT}d"

PRINT_INTERVAL_SECONDS = 1.0

# --- Network Configuration (fixed) ---
LOCAL_IP = "192.168.1.201"
LOCAL_RECV_PORT = 57831
LOCAL_SEND_PORT = 57832

SERVER_IP = "192.168.1.100"
SERVER_SEND_PORT = 3829     # RTOS port that sends state packets
SERVER_RECV_PORT = 28000    # RTOS port that receives joint commands


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Admittance controller. Receives joint state and F/T readings from "
            "the RTOS, applies impedance offset on the nominal Cartesian target, "
            "solves IK, and sends the resulting joint command back to the RTOS."
        )
    )
    parser.add_argument("--gx", type=float, default=0.583,
                        help="nominal target X in meters")
    parser.add_argument("--gy", type=float, default=0.0,
                        help="nominal target Y in meters")
    parser.add_argument("--gz", type=float, default=0.653,
                        help="nominal target Z in meters")
    parser.add_argument("--yaw", type=float, default=0.0,
                        help="nominal target yaw in degrees")
    return parser.parse_args()


def start_admittance_controller(config):
    controller = FANUCController()
    recv_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    send_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    try:
        recv_sock.bind((LOCAL_IP, LOCAL_RECV_PORT))
        send_sock.bind((LOCAL_IP, LOCAL_SEND_PORT))

        print(f"Listening for RTOS state on {LOCAL_IP}:{LOCAL_RECV_PORT}")
        print(
            f"Sending joint commands from {LOCAL_IP}:{LOCAL_SEND_PORT} "
            f"to {SERVER_IP}:{SERVER_RECV_PORT}"
        )
        print(
            f"Nominal target: Gx={config.gx:.4f} m, Gy={config.gy:.4f} m, "
            f"Gz={config.gz:.4f} m, Yaw={config.yaw:.3f} deg"
        )
        print("Press Ctrl+C to stop.\n")

        last_print_time = 0.0

        while True:
            data, addr = recv_sock.recvfrom(1024)
            sender_ip, sender_port = addr

            if sender_ip != SERVER_IP or sender_port != SERVER_SEND_PORT:
                continue
            if len(data) != RECEIVED_BYTES:
                continue

            unpacked = struct.unpack(RECEIVED_FORMAT, data)
            Fx, Fy, Fz = unpacked[12], unpacked[13], unpacked[14]
            Tz = unpacked[17]

            target_cart = controller.impedanceOffset(
                config.gx, config.gy, config.gz, config.yaw,
                Fx, Fy, Fz, Tz,
            )
            joint_command = controller.fanucIK(*target_cart)

            packed = struct.pack(SEND_FORMAT, *joint_command)
            send_sock.sendto(packed, (SERVER_IP, SERVER_RECV_PORT))

            now = time.time()
            if now - last_print_time >= PRINT_INTERVAL_SECONDS:
                Gx_new, Gy_new, Gz_new, Yaw_new = target_cart
                joint_str = ", ".join(f"{j:7.2f}" for j in joint_command)
                print(
                    f"F=({Fx:7.2f}, {Fy:7.2f}, {Fz:7.2f}) N  Tz={Tz:6.2f} Nm | "
                    f"target=({Gx_new:.4f}, {Gy_new:.4f}, {Gz_new:.4f}) m, "
                    f"yaw={Yaw_new:6.2f} deg | "
                    f"J=[{joint_str}]"
                )
                last_print_time = now

    except KeyboardInterrupt:
        print("\nStopping admittance controller.")
    except Exception as error:
        print(f"An error occurred: {error}")
    finally:
        recv_sock.close()
        send_sock.close()
        print("Sockets closed.")


if __name__ == "__main__":
    start_admittance_controller(parse_args())
