#!/usr/bin/env python3
"""Calibrate camera-wire force as a function of gripper yaw.

This script directly talks to the FANUC RTOS UDP endpoint. It holds the
current TCP position, sweeps the gripper yaw through a range of absolute yaw
commands, waits for the cable to settle at each angle, and records the force
sensor readings while the robot is not touching anything.

Do not run this at the same time as run-robot-controller.sh or policy_client.py.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import socket
import struct
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from fanucController import FANUCController


RECEIVED_VALUE_COUNT = 24
RECEIVED_FORMAT = f"<{RECEIVED_VALUE_COUNT}d"
RECEIVED_BYTES = struct.calcsize(RECEIVED_FORMAT)

SEND_VALUE_COUNT = 30
SEND_FORMAT = f"<{SEND_VALUE_COUNT}d"

LOCAL_IP = "192.168.1.201"
LOCAL_RECV_PORT = 57831
LOCAL_SEND_PORT = 57832
SERVER_IP = "192.168.1.100"
SERVER_SEND_PORT = 3829
SERVER_RECV_PORT = 3828

MIN_GRIPPER_YAW_DEG = -180.0
MAX_GRIPPER_YAW_DEG = 180.0


@dataclass
class RobotState:
    x_m: float
    y_m: float
    z_m: float
    vx_m_s: float
    vy_m_s: float
    vz_m_s: float
    fx_n: float
    fy_n: float
    fz_n: float
    tx_nm: float
    ty_nm: float
    tz_nm: float
    wall_ns: int
    perf_ns: int

    @property
    def force_magnitude_n(self) -> float:
        return math.sqrt(self.fx_n * self.fx_n + self.fy_n * self.fy_n + self.fz_n * self.fz_n)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Sweep gripper yaw while holding the current TCP position and record "
            "force sensor readings for camera-wire force compensation."
        )
    )
    parser.add_argument("--yaw-min-deg", type=float, default=-180.0)
    parser.add_argument("--yaw-max-deg", type=float, default=180.0)
    parser.add_argument("--yaw-step-deg", type=float, default=10.0)
    parser.add_argument(
        "--repeat",
        type=int,
        default=1,
        help="number of full sweeps; even repeats are run in reverse order to reduce drift bias",
    )
    parser.add_argument("--settle-s", type=float, default=1.0, help="time to hold each yaw before sampling")
    parser.add_argument("--sample-s", type=float, default=2.0, help="time to record force at each yaw")
    parser.add_argument(
        "--command-hz",
        type=float,
        default=30.0,
        help="maximum command/send rate while settling and sampling",
    )
    parser.add_argument(
        "--hold-x-m",
        type=float,
        default=None,
        help="optional fixed TCP x target; default is the current measured x at startup",
    )
    parser.add_argument(
        "--hold-y-m",
        type=float,
        default=None,
        help="optional fixed TCP y target; default is the current measured y at startup",
    )
    parser.add_argument(
        "--hold-z-m",
        type=float,
        default=None,
        help="optional fixed TCP z target; default is the current measured z at startup",
    )
    parser.add_argument(
        "--max-force-n",
        type=float,
        default=80.0,
        help="abort if measured force magnitude exceeds this value; set <=0 to disable",
    )
    parser.add_argument("--local-ip", default=LOCAL_IP)
    parser.add_argument("--local-recv-port", type=int, default=LOCAL_RECV_PORT)
    parser.add_argument("--local-send-port", type=int, default=LOCAL_SEND_PORT)
    parser.add_argument("--server-ip", default=SERVER_IP)
    parser.add_argument("--server-send-port", type=int, default=SERVER_SEND_PORT)
    parser.add_argument("--server-recv-port", type=int, default=SERVER_RECV_PORT)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="directory for calibration outputs; default log/wire_force_yaw_<timestamp>",
    )
    return parser.parse_args()


def clamp_yaw(yaw_deg: float) -> float:
    return max(MIN_GRIPPER_YAW_DEG, min(MAX_GRIPPER_YAW_DEG, float(yaw_deg)))


def make_yaw_sequence(yaw_min: float, yaw_max: float, yaw_step: float) -> list[float]:
    if yaw_step <= 0:
        raise ValueError("--yaw-step-deg must be positive")
    if yaw_max < yaw_min:
        raise ValueError("--yaw-max-deg must be >= --yaw-min-deg")

    values = []
    yaw = yaw_min
    eps = yaw_step * 1e-6
    while yaw <= yaw_max + eps:
        values.append(clamp_yaw(yaw))
        yaw += yaw_step
    if values[-1] != clamp_yaw(yaw_max):
        values.append(clamp_yaw(yaw_max))
    return values


def recv_robot_state(sock: socket.socket, server_ip: str, server_send_port: int) -> RobotState | None:
    while True:
        data, addr = sock.recvfrom(4096)
        sender_ip, sender_port = addr
        if sender_ip != server_ip or sender_port != server_send_port:
            continue
        if len(data) != RECEIVED_BYTES:
            continue
        values = struct.unpack(RECEIVED_FORMAT, data)
        return RobotState(
            x_m=float(values[0]),
            y_m=float(values[1]),
            z_m=float(values[2]),
            vx_m_s=float(values[12]),
            vy_m_s=float(values[13]),
            vz_m_s=float(values[14]),
            fx_n=float(values[18]),
            fy_n=float(values[19]),
            fz_n=float(values[20]),
            tx_nm=float(values[21]),
            ty_nm=float(values[22]),
            tz_nm=float(values[23]),
            wall_ns=time.time_ns(),
            perf_ns=time.perf_counter_ns(),
        )


def send_hold_command(
    sock: socket.socket,
    controller: FANUCController,
    robot: RobotState,
    hold_xyz: tuple[float, float, float],
    yaw_deg: float,
    server_ip: str,
    server_recv_port: int,
) -> None:
    x_m, y_m, z_m = hold_xyz
    command = controller.fanucXYZYawConverter(
        x_m,
        y_m,
        z_m,
        math.radians(clamp_yaw(yaw_deg)),
        robot.x_m,
        robot.y_m,
        robot.z_m,
        robot.fx_n,
        robot.fy_n,
        robot.fz_n,
        robot.vx_m_s,
        robot.vy_m_s,
        robot.vz_m_s,
    )
    sock.sendto(struct.pack(SEND_FORMAT, *command), (server_ip, server_recv_port))


def mean_std(values: list[float]) -> tuple[float, float]:
    if not values:
        return float("nan"), float("nan")
    arr = np.asarray(values, dtype=np.float64)
    return float(np.mean(arr)), float(np.std(arr))


def write_summary(raw_rows: list[dict[str, float | int | str]], output_dir: Path, config: dict[str, object]) -> None:
    grouped: dict[tuple[int, float], list[dict[str, float | int | str]]] = {}
    for row in raw_rows:
        key = (int(row["repeat_index"]), float(row["yaw_deg"]))
        grouped.setdefault(key, []).append(row)

    summary_rows = []
    for (repeat_index, yaw_deg), rows in sorted(grouped.items(), key=lambda item: (item[0][0], item[0][1])):
        fx = [float(row["Fx_N"]) for row in rows]
        fy = [float(row["Fy_N"]) for row in rows]
        fz = [float(row["Fz_N"]) for row in rows]
        mag = [float(row["force_magnitude_N"]) for row in rows]
        fx_mean, fx_std = mean_std(fx)
        fy_mean, fy_std = mean_std(fy)
        fz_mean, fz_std = mean_std(fz)
        mag_mean, mag_std = mean_std(mag)
        summary_rows.append(
            {
                "repeat_index": repeat_index,
                "yaw_deg": yaw_deg,
                "sample_count": len(rows),
                "Fx_mean_N": fx_mean,
                "Fx_std_N": fx_std,
                "Fy_mean_N": fy_mean,
                "Fy_std_N": fy_std,
                "Fz_mean_N": fz_mean,
                "Fz_std_N": fz_std,
                "force_magnitude_mean_N": mag_mean,
                "force_magnitude_std_N": mag_std,
            }
        )

    all_by_yaw: dict[float, list[dict[str, float | int | str]]] = {}
    for row in raw_rows:
        all_by_yaw.setdefault(float(row["yaw_deg"]), []).append(row)

    compensation = []
    for yaw_deg, rows in sorted(all_by_yaw.items()):
        fx_mean, fx_std = mean_std([float(row["Fx_N"]) for row in rows])
        fy_mean, fy_std = mean_std([float(row["Fy_N"]) for row in rows])
        fz_mean, fz_std = mean_std([float(row["Fz_N"]) for row in rows])
        mag_mean, mag_std = mean_std([float(row["force_magnitude_N"]) for row in rows])
        compensation.append(
            {
                "yaw_deg": yaw_deg,
                "sample_count": len(rows),
                "wire_force_mean_N": [fx_mean, fy_mean, fz_mean],
                "wire_force_std_N": [fx_std, fy_std, fz_std],
                "wire_force_magnitude_mean_N": mag_mean,
                "wire_force_magnitude_std_N": mag_std,
            }
        )

    summary_path = output_dir / "wire_force_yaw_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "repeat_index",
            "yaw_deg",
            "sample_count",
            "Fx_mean_N",
            "Fx_std_N",
            "Fy_mean_N",
            "Fy_std_N",
            "Fz_mean_N",
            "Fz_std_N",
            "force_magnitude_mean_N",
            "force_magnitude_std_N",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)

    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "config": config,
        "compensation_table": compensation,
        "notes": (
            "Subtract interpolated wire_force_mean_N from measured Fx/Fy/Fz by yaw_deg "
            "before using force as task contact force."
        ),
    }
    with (output_dir / "wire_force_yaw_compensation.json").open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def main() -> None:
    args = parse_args()
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    output_dir = args.output_dir or (REPO_ROOT / "log" / f"wire_force_yaw_{timestamp}")
    output_dir.mkdir(parents=True, exist_ok=True)

    yaw_values = make_yaw_sequence(args.yaw_min_deg, args.yaw_max_deg, args.yaw_step_deg)
    config = vars(args).copy()
    config["output_dir"] = str(output_dir)
    config["yaw_values"] = yaw_values

    with (output_dir / "wire_force_yaw_config.json").open("w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, default=str)

    recv_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    recv_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    recv_sock.bind((args.local_ip, args.local_recv_port))
    recv_sock.settimeout(2.0)

    send_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    send_sock.bind((args.local_ip, args.local_send_port))

    controller = FANUCController()
    raw_path = output_dir / "wire_force_yaw_raw.csv"
    raw_rows: list[dict[str, float | int | str]] = []

    print("Wire force calibration")
    print("Make sure the gripper/camera is not touching anything.")
    print("Do not run run-robot-controller.sh or policy_client.py at the same time.")
    print(f"Waiting for RTOS robot state on {args.local_ip}:{args.local_recv_port} ...")

    first_state = recv_robot_state(recv_sock, args.server_ip, args.server_send_port)
    if first_state is None:
        raise RuntimeError("failed to receive initial robot state")

    hold_xyz = (
        float(args.hold_x_m) if args.hold_x_m is not None else first_state.x_m,
        float(args.hold_y_m) if args.hold_y_m is not None else first_state.y_m,
        float(args.hold_z_m) if args.hold_z_m is not None else first_state.z_m,
    )

    print(f"Holding TCP position: x={hold_xyz[0]:.4f}, y={hold_xyz[1]:.4f}, z={hold_xyz[2]:.4f} m")
    print(f"Yaw sweep: {yaw_values[0]:.1f} -> {yaw_values[-1]:.1f} deg, {len(yaw_values)} points")
    print(f"Output: {output_dir}")

    fieldnames = [
        "row_index",
        "repeat_index",
        "phase",
        "yaw_deg",
        "t_wall_ns",
        "t_perf_ns",
        "curr_x_m",
        "curr_y_m",
        "curr_z_m",
        "vx_m_s",
        "vy_m_s",
        "vz_m_s",
        "Fx_N",
        "Fy_N",
        "Fz_N",
        "Tx_Nm",
        "Ty_Nm",
        "Tz_Nm",
        "force_magnitude_N",
    ]

    row_index = 0
    command_period_s = 1.0 / max(float(args.command_hz), 1e-6)
    last_send_perf = 0.0

    try:
        with raw_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()

            for repeat_index in range(int(args.repeat)):
                sweep = yaw_values if repeat_index % 2 == 0 else list(reversed(yaw_values))
                for yaw_deg in sweep:
                    controller.resetBackDriveLock()

                    for phase, duration_s in (("settle", args.settle_s), ("sample", args.sample_s)):
                        phase_end = time.perf_counter() + max(float(duration_s), 0.0)
                        phase_sample_count = 0
                        while time.perf_counter() < phase_end:
                            robot = recv_robot_state(recv_sock, args.server_ip, args.server_send_port)
                            if robot is None:
                                continue

                            if args.max_force_n > 0 and robot.force_magnitude_n > args.max_force_n:
                                raise RuntimeError(
                                    f"force magnitude {robot.force_magnitude_n:.2f} N exceeds "
                                    f"--max-force-n {args.max_force_n:.2f} N at yaw={yaw_deg:.1f}"
                                )

                            now_perf = time.perf_counter()
                            if now_perf - last_send_perf >= command_period_s:
                                send_hold_command(
                                    send_sock,
                                    controller,
                                    robot,
                                    hold_xyz,
                                    yaw_deg,
                                    args.server_ip,
                                    args.server_recv_port,
                                )
                                last_send_perf = now_perf

                            row = {
                                "row_index": row_index,
                                "repeat_index": repeat_index,
                                "phase": phase,
                                "yaw_deg": yaw_deg,
                                "t_wall_ns": robot.wall_ns,
                                "t_perf_ns": robot.perf_ns,
                                "curr_x_m": robot.x_m,
                                "curr_y_m": robot.y_m,
                                "curr_z_m": robot.z_m,
                                "vx_m_s": robot.vx_m_s,
                                "vy_m_s": robot.vy_m_s,
                                "vz_m_s": robot.vz_m_s,
                                "Fx_N": robot.fx_n,
                                "Fy_N": robot.fy_n,
                                "Fz_N": robot.fz_n,
                                "Tx_Nm": robot.tx_nm,
                                "Ty_Nm": robot.ty_nm,
                                "Tz_Nm": robot.tz_nm,
                                "force_magnitude_N": robot.force_magnitude_n,
                            }
                            if phase == "sample":
                                writer.writerow(row)
                                raw_rows.append(row)
                                row_index += 1
                                phase_sample_count += 1

                    recent = [r for r in raw_rows if int(r["repeat_index"]) == repeat_index and float(r["yaw_deg"]) == yaw_deg]
                    fx_mean, _ = mean_std([float(r["Fx_N"]) for r in recent])
                    fy_mean, _ = mean_std([float(r["Fy_N"]) for r in recent])
                    fz_mean, _ = mean_std([float(r["Fz_N"]) for r in recent])
                    mag_mean, mag_std = mean_std([float(r["force_magnitude_N"]) for r in recent])
                    print(
                        f"repeat={repeat_index} yaw={yaw_deg:7.2f} deg "
                        f"samples={len(recent):4d} "
                        f"Fmean=({fx_mean:7.3f}, {fy_mean:7.3f}, {fz_mean:7.3f}) N "
                        f"|F|={mag_mean:7.3f}+/-{mag_std:6.3f} N"
                    )

            f.flush()

    except KeyboardInterrupt:
        print("\nInterrupted. Writing summary from collected samples so far.")

    if raw_rows:
        write_summary(raw_rows, output_dir, config)
        print(f"Saved raw samples: {raw_path}")
        print(f"Saved summary: {output_dir / 'wire_force_yaw_summary.csv'}")
        print(f"Saved compensation table: {output_dir / 'wire_force_yaw_compensation.json'}")
    else:
        print("No sample rows collected; no summary written.")


if __name__ == "__main__":
    main()
