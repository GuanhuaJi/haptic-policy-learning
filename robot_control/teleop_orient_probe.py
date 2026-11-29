#!/usr/bin/env python3
"""Orientation-convention probe for the FANUC RTOS command block [3:6].

Standalone experiment tool (NOT the production controller). It owns the RTOS
link, holds the end-effector at a latched position with a stiff spring, and
sweeps ONE Euler slot of the command's [3:6] block in small bounded steps while
logging the measured orientation block [3:12] reported back by the RTOS. Feed
the CSV to ``teleop_convention_fit.py`` to recover the RTOS Euler convention.

SAFETY -- read before running:
  * Run with the production controller STOPPED. This tool is the sole RTOS
    driver while it runs.
  * Clear the workspace, empty the gripper, keep an E-STOP in hand.
  * First park the robot at a safe neutral via the normal controller (gripper
    DOWN, yaw ~ 0), then stop it and start this tool. The baseline command is
    [yaw=0, 0, pi]; if the robot was parked there, startup causes NO motion.
  * Position is held at the first measured pose (stiff). Only orientation moves.
  * Without --i-have-estop-ready the tool runs HOLD ONLY (zero offset): it never
    perturbs orientation, so you can first confirm zero motion + that [3:12]
    decodes. Motion sweep requires the flag.
  * Ctrl-C ramps the offset back to 0 and holds baseline before exiting.

The command layout / gains mirror fanucController.fanucXYZYawConverter exactly:
  [0:3] pos(m)  [3:6] euler(rad)=[yaw,0,pi]  [6:12] vel=0
  [12:18] Kp    [18:24] Kd    [24:27] Mass    [27:30] Inertia
"""
from __future__ import annotations

import argparse
import csv
import math
import signal
import socket
import struct
import time

import numpy as np

# --- RTOS link (mirrors 3-admittance_controller_consolidate.py) -------------
LOCAL_IP = "192.168.1.201"
LOCAL_RECV_PORT = 57831
LOCAL_SEND_PORT = 57832
SERVER_IP = "192.168.1.100"
SERVER_SEND_PORT = 3829   # RTOS -> us (state)
SERVER_RECV_PORT = 3828   # us -> RTOS (command)

RECEIVED_FORMAT = "<24d"
RECEIVED_BYTES = struct.calcsize(RECEIVED_FORMAT)
SEND_FORMAT = "<30d"

# --- command gains (verbatim from fanucController.fanucXYZYawConverter) ------
KP = [600.0, 600.0, 600.0, 200.0, 200.0, 20.0]
KD = [300.0, 300.0, 300.0, 250.0, 250.0, 25.0]
MASS = [2.0, 2.0, 2.0]
INERTIA = [2.0, 2.0, 0.2]

BASELINE_EULER = (0.0, 0.0, math.pi)   # [yaw, 0, pi] == current "pointing down"

_stop = False


def _on_sigint(_signum, _frame):
    global _stop
    _stop = True


def build_command(pos_m, euler_rad):
    return [
        float(pos_m[0]), float(pos_m[1]), float(pos_m[2]),
        float(euler_rad[0]), float(euler_rad[1]), float(euler_rad[2]),
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        *KP, *KD, *MASS, *INERTIA,
    ]


def decode_feedback(data):
    """Return (pos_m(3,), R_best(3x3) or None, layout, raw9)."""
    vals = struct.unpack(RECEIVED_FORMAT, data)
    pos = np.array(vals[0:3], dtype=float)
    raw9 = np.array(vals[3:12], dtype=float)
    row = raw9.reshape(3, 3)            # row-major
    col = raw9.reshape(3, 3, order="F")  # column-major
    best, layout = None, "none"
    for R, name in ((row, "row-major"), (col, "col-major")):
        if np.allclose(R @ R.T, np.eye(3), atol=1e-3) and abs(np.linalg.det(R) - 1.0) < 1e-3:
            best, layout = R, name
            break
    return pos, best, layout, raw9


def build_schedule(axis, step_deg, max_deg, dwell_s, do_negative, estop_ready):
    """List of (offset_rad, dwell_s). HOLD-ONLY (single 0) without estop flag."""
    if not estop_ready:
        return [(0.0, dwell_s)]
    steps = max(1, int(round(max_deg / step_deg)))
    up = [i * step_deg for i in range(steps + 1)]      # 0..max
    down = up[::-1][1:]                                 # max-step..0
    seq_deg = up + down
    if do_negative:
        ndown = [-d for d in up[1:]]                    # -step..-max
        nup = ndown[::-1][1:] + [0.0]                   # -max+step..0
        seq_deg += ndown + nup
    return [(math.radians(d), dwell_s) for d in seq_deg]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--axis", type=int, choices=(0, 1, 2), default=1,
                    help="which [3:6] slot to perturb (0=yaw slot, 1=middle/'0' slot, 2='pi' slot). default 1")
    ap.add_argument("--step-deg", type=float, default=3.0, help="step size, deg (default 3)")
    ap.add_argument("--max-deg", type=float, default=15.0, help="max |offset|, deg (default 15)")
    ap.add_argument("--dwell-s", type=float, default=1.5, help="hold time per step, s (default 1.5)")
    ap.add_argument("--hold-s", type=float, default=3.0, help="initial baseline hold before sweep, s")
    ap.add_argument("--rate-hz", type=float, default=100.0, help="command send rate (default 100)")
    ap.add_argument("--negative", action="store_true", help="also sweep the negative side")
    ap.add_argument("--csv", default="orient_probe_log.csv", help="output CSV path")
    ap.add_argument("--i-have-estop-ready", action="store_true",
                    help="REQUIRED to actually move orientation; without it the tool only HOLDs baseline")
    ap.add_argument("--static-deg", default=None,
                    help="hold one ABSOLUTE euler 'e0,e1,e2' (deg) instead of sweeping; "
                         "to confirm composition order. each within 30 deg of baseline 0,0,180")
    ap.add_argument("--static-dwell-s", type=float, default=8.0,
                    help="settle time for --static-deg hold (default 8)")
    args = ap.parse_args()

    if args.max_deg > 30.0:
        ap.error("--max-deg capped at 30 for safety; pass a smaller value")

    static_euler = None
    if args.static_deg is not None:
        vals = [float(v) for v in args.static_deg.replace(" ", "").split(",")]
        if len(vals) != 3:
            ap.error("--static-deg needs 3 comma-separated deg angles, e.g. 20,20,180")
        base_deg = [0.0, 0.0, 180.0]
        for i, v in enumerate(vals):
            if abs(v - base_deg[i]) > 30.0:
                ap.error(f"--static-deg slot {i}={v} deviates >30 deg from baseline {base_deg[i]}")
        if not args.i_have_estop_ready:
            ap.error("--static-deg moves the robot; also pass --i-have-estop-ready")
        static_euler = tuple(math.radians(v) for v in vals)

    signal.signal(signal.SIGINT, _on_sigint)

    recv = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    send = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        recv.bind((LOCAL_IP, LOCAL_RECV_PORT))
        send.bind((LOCAL_IP, LOCAL_SEND_PORT))
    except OSError as e:
        raise SystemExit(f"socket bind failed ({e}); is the main controller still running? stop it first.")
    recv.settimeout(0.2)

    print("Waiting for first RTOS state packet ... (is the RTOS sending?)")
    pos_latched = None
    while pos_latched is None and not _stop:
        try:
            data, addr = recv.recvfrom(1024)
        except socket.timeout:
            continue
        if addr[0] != SERVER_IP or addr[1] != SERVER_SEND_PORT or len(data) != RECEIVED_BYTES:
            continue
        pos_latched, R, layout, _raw = decode_feedback(data)
        print(f"Latched hold position = {np.round(pos_latched, 4)} m")
        print(f"[3:12] decodes as a valid rotation matrix: {layout}")
        if R is None:
            print("WARNING: [3:12] is NOT an orthonormal matrix in either layout -- "
                  "it may not be the measured rotation. Logging raw values anyway.")

    if _stop or pos_latched is None:
        print("aborted before start.")
        return

    if not args.i_have_estop_ready:
        print("\n*** HOLD-ONLY mode (no --i-have-estop-ready): baseline [0,0,pi], NO orientation motion. ***")
        print("*** Confirm the robot stays still and [3:12] logs sensibly, then re-run with the flag. ***\n")
    else:
        print(f"\n*** SWEEP mode: axis={args.axis}, step={args.step_deg} deg, max={args.max_deg} deg, "
              f"{'+/-' if args.negative else '+'} side. E-STOP READY. ***\n")

    schedule = build_schedule(args.axis, args.step_deg, args.max_deg, args.dwell_s,
                              args.negative, args.i_have_estop_ready)
    dt = 1.0 / args.rate_hz

    f = open(args.csv, "w", newline="")
    writer = csv.writer(f)
    writer.writerow(["t_s", "phase", "cmd_e0_rad", "cmd_e1_rad", "cmd_e2_rad",
                     "offset_deg", "layout"] + [f"R{i}{j}" for i in range(3) for j in range(3)]
                    + [f"raw{i}" for i in range(9)])
    t0 = time.perf_counter()

    last_euler = list(BASELINE_EULER)

    def send_euler_and_log(euler, phase, offset_deg=0.0):
        last_euler[:] = euler
        send.sendto(struct.pack(SEND_FORMAT, *build_command(pos_latched, euler)),
                    (SERVER_IP, SERVER_RECV_PORT))
        R = None; layout = "none"; raw9 = [float("nan")] * 9
        try:
            data, addr = recv.recvfrom(1024)
            if addr[0] == SERVER_IP and addr[1] == SERVER_SEND_PORT and len(data) == RECEIVED_BYTES:
                _pos, R, layout, raw = decode_feedback(data)
                raw9 = list(raw)
        except socket.timeout:
            pass
        Rflat = list(np.asarray(R).reshape(-1)) if R is not None else [float("nan")] * 9
        writer.writerow([f"{time.perf_counter()-t0:.4f}", phase,
                         f"{euler[0]:.6f}", f"{euler[1]:.6f}", f"{euler[2]:.6f}",
                         f"{offset_deg:.3f}", layout] + Rflat + raw9)

    def send_and_log(offset_rad, phase):
        euler = list(BASELINE_EULER)
        euler[args.axis] = BASELINE_EULER[args.axis] + offset_rad
        send_euler_and_log(euler, phase, math.degrees(offset_rad))

    try:
        # initial baseline hold
        t_end = time.perf_counter() + args.hold_s
        while time.perf_counter() < t_end and not _stop:
            send_and_log(0.0, "hold")
            time.sleep(dt)

        if static_euler is not None:
            print(f"  -> STATIC euler_deg=("
                  f"{math.degrees(static_euler[0]):.1f},{math.degrees(static_euler[1]):.1f},"
                  f"{math.degrees(static_euler[2]):.1f}) hold {args.static_dwell_s}s")
            t_end = time.perf_counter() + args.static_dwell_s
            while time.perf_counter() < t_end and not _stop:
                send_euler_and_log(list(static_euler), "static")
                time.sleep(dt)
        else:
            for offset_rad, dwell in schedule:
                if _stop:
                    break
                print(f"  -> offset {math.degrees(offset_rad):+.1f} deg (hold {dwell}s)")
                t_end = time.perf_counter() + dwell
                while time.perf_counter() < t_end and not _stop:
                    send_and_log(offset_rad, "sweep")
                    time.sleep(dt)
    finally:
        # ramp every euler component smoothly back to baseline
        print("returning to baseline [0,0,pi] ...")
        start = list(last_euler)
        ramp_steps = 60
        for k in range(ramp_steps, -1, -1):
            frac = k / ramp_steps
            euler = [BASELINE_EULER[i] + (start[i] - BASELINE_EULER[i]) * frac for i in range(3)]
            send_euler_and_log(euler, "return")
            time.sleep(dt)
        t_end = time.perf_counter() + 1.0
        while time.perf_counter() < t_end:
            send_euler_and_log(list(BASELINE_EULER), "return")
            time.sleep(dt)
        f.close()
        recv.close()
        send.close()
        print(f"done. log -> {args.csv}")


if __name__ == "__main__":
    main()
