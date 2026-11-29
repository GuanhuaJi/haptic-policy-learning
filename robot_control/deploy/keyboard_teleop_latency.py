#!/usr/bin/env python3
"""Keyboard jog + key-to-motion latency meter for the FANUC.

Hold a key to jog the robot along one base-frame axis at a fixed speed, and the
tool measures the latency between the physical key press and the robot actually
starting to move (detected from the measured EEF position stream).

    a  (hold)  -> jog LEFT   at --speed-cm-s   (default 1 cm/s)
    r  (hold)  -> jog RIGHT  at --speed-cm-s
    q / Esc    -> quit (also stops and holds position)

Key press/release are captured with pynput (real KeyPress/KeyRelease events with
perf_counter timestamps), not terminal auto-repeat, so the first-press timestamp
is accurate. X auto-repeat release/press pairs during a hold are debounced so the
jog stays smooth.

Commands go through the same path as the real controller/deployment:
FANUCController.fanucXYZYawConverter -> UDP to the RTOS. Only the commanded axis
moves; position is integrated at the fixed jog speed while the key is held and
frozen on release. Travel is clamped to +/- --max-travel-m from the start pose.

Latency reported per press:
  * press -> first command sent   (software/loop latency on this PC)
  * press -> robot starts moving   (full loop incl. network + RTOS + mechanics),
    detected when the measured EEF position leaves a --move-threshold-mm ball.

Do NOT run run-robot-controller.sh / policy_client.py at the same time (they bind
the same UDP ports).
"""
from __future__ import annotations

import argparse
import csv
import math
import socket
import struct
import sys
import threading
import time
from collections import deque
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from fanucController import FANUCController
from pynput import keyboard

# --- UDP protocol / addressing (must match the controller and policy_client) --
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

AXIS_INDEX = {"x": 0, "y": 1, "z": 2}


class RobotState:
    __slots__ = ("pos", "vel", "force", "recv_perf")

    def __init__(self) -> None:
        self.pos = [0.0, 0.0, 0.0]
        self.vel = [0.0, 0.0, 0.0]
        self.force = [0.0, 0.0, 0.0]
        self.recv_perf = 0.0


def drain_latest_state(recv_sock: socket.socket, state: RobotState | None) -> RobotState | None:
    newest = state
    while True:
        try:
            data, addr = recv_sock.recvfrom(1024)
        except BlockingIOError:
            break
        if addr[0] != SERVER_IP or addr[1] != SERVER_SEND_PORT or len(data) != RECEIVED_BYTES:
            continue
        u = struct.unpack(RECEIVED_FORMAT, data)
        s = RobotState()
        s.pos = [float(u[0]), float(u[1]), float(u[2])]
        s.vel = [float(u[12]), float(u[13]), float(u[14])]
        s.force = [float(u[18]), float(u[19]), float(u[20])]
        s.recv_perf = time.perf_counter()
        newest = s
    return newest


def wait_for_state(recv_sock: socket.socket, timeout_s: float = 5.0) -> RobotState:
    deadline = time.perf_counter() + timeout_s
    state: RobotState | None = None
    while time.perf_counter() < deadline:
        state = drain_latest_state(recv_sock, state)
        if state is not None:
            return state
        time.sleep(0.01)
    raise RuntimeError(f"no RTOS state on {LOCAL_IP}:{LOCAL_RECV_PORT} within {timeout_s}s -- is the robot streaming?")


class Keyboard:
    """Thread-safe held-key tracking with X auto-repeat debounce.

    on_press/on_release run in the pynput listener thread. The main loop reads
    held() and drains press_events() for latency timing.
    """

    def __init__(self, keys: set[str], release_debounce_s: float = 0.05) -> None:
        self._keys = keys
        self._debounce = release_debounce_s
        self._lock = threading.Lock()
        self._held: dict[str, float] = {}
        self._pending_release: dict[str, float] = {}
        self._press_events: deque[tuple[str, float]] = deque()
        self.quit = False

    @staticmethod
    def _name(key) -> str | None:
        if isinstance(key, keyboard.KeyCode) and key.char is not None:
            return key.char.lower()
        if key == keyboard.Key.esc:
            return "esc"
        return None

    def on_press(self, key) -> None:
        now = time.perf_counter()
        name = self._name(key)
        if name is None:
            return
        with self._lock:
            if name in ("q", "esc"):
                self.quit = True
                return
            if name not in self._keys:
                return
            # An auto-repeat press cancels a just-seen release for the same key.
            self._pending_release.pop(name, None)
            if name not in self._held:
                self._held[name] = now
                self._press_events.append((name, now))

    def on_release(self, key) -> None:
        now = time.perf_counter()
        name = self._name(key)
        if name is None or name not in self._keys:
            return
        with self._lock:
            self._pending_release[name] = now

    def held(self) -> set[str]:
        now = time.perf_counter()
        with self._lock:
            # Finalize releases that were not followed by an auto-repeat press.
            for name, t in list(self._pending_release.items()):
                if now - t >= self._debounce:
                    self._held.pop(name, None)
                    self._pending_release.pop(name, None)
            return set(self._held.keys())

    def drain_press_events(self) -> list[tuple[str, float]]:
        with self._lock:
            events = list(self._press_events)
            self._press_events.clear()
        return events


def send_command(send_sock, controller, state, target, yaw_deg):
    udp_cmd = controller.fanucXYZYawConverter(
        target[0], target[1], target[2], math.radians(yaw_deg),
        state.pos[0], state.pos[1], state.pos[2],
        state.force[0], state.force[1], state.force[2],
        state.vel[0], state.vel[1], state.vel[2],
    )
    send_sock.sendto(struct.pack(SEND_FORMAT, *udp_cmd), (SERVER_IP, SERVER_RECV_PORT))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--axis", choices=("x", "y", "z"), default="y", help="base-frame jog axis (default y = lateral)")
    p.add_argument("--left-key", default="a", help="hold-to-jog-negative key (default a)")
    p.add_argument("--right-key", default="r", help="hold-to-jog-positive key (default r)")
    p.add_argument("--invert", action="store_true", help="swap which direction left/right map to on the axis")
    p.add_argument("--speed-cm-s", type=float, default=1.0, help="jog speed in cm/s (default 1.0)")
    p.add_argument("--yaw", type=float, default=0.0, help="fixed gripper yaw in degrees held during jog")
    p.add_argument("--max-travel-m", type=float, default=0.15, help="clamp travel to +/- this from the start pose")
    p.add_argument("--move-threshold-mm", type=float, default=0.3,
                   help="measured displacement that counts as 'robot started moving'")
    p.add_argument("--rate-hz", type=float, default=200.0, help="command loop rate")
    p.add_argument("--log", type=Path, default=None, help="optional CSV to append latency measurements to")
    args = p.parse_args()

    axis = AXIS_INDEX[args.axis]
    speed = args.speed_cm_s / 100.0  # m/s
    left_dir = 1.0 if args.invert else -1.0
    right_dir = -left_dir
    move_thresh_m = args.move_threshold_mm / 1000.0
    dt_target = 1.0 / max(args.rate_hz, 1.0)

    keys = {args.left_key.lower(), args.right_key.lower()}
    kb = Keyboard(keys)
    listener = keyboard.Listener(on_press=kb.on_press, on_release=kb.on_release)
    listener.start()

    controller = FANUCController()
    controller.resetBackDriveLock()

    recv_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    recv_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    recv_sock.bind((LOCAL_IP, LOCAL_RECV_PORT))
    recv_sock.setblocking(False)
    send_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    send_sock.bind((LOCAL_IP, LOCAL_SEND_PORT))

    log_writer = None
    log_file = None
    if args.log is not None:
        new = not args.log.exists()
        log_file = args.log.open("a", newline="")
        log_writer = csv.writer(log_file)
        if new:
            log_writer.writerow(["key", "axis", "press_to_cmd_ms", "press_to_move_ms", "wall_iso"])

    print(f"Axis: {args.axis}   speed: {args.speed_cm_s:.2f} cm/s   yaw: {args.yaw:.1f} deg")
    print(f"Hold '{args.left_key}' = jog {'+' if left_dir > 0 else '-'}{args.axis}  (nominally LEFT)")
    print(f"Hold '{args.right_key}' = jog {'+' if right_dir > 0 else '-'}{args.axis}  (nominally RIGHT)")
    print("If left/right feel swapped, re-run with --invert.  q/Esc to quit.")

    try:
        state = wait_for_state(recv_sock)
        start_axis = state.pos[axis]
        target = list(state.pos)
        print(f"RTOS OK. Start pose ({state.pos[0]:.4f}, {state.pos[1]:.4f}, {state.pos[2]:.4f}); "
              f"jog window {args.axis} in [{start_axis - args.max_travel_m:.4f}, {start_axis + args.max_travel_m:.4f}]")
        print("Ready. Hold a key to jog.")

        # Pending latency measurements: press_perf, base measured axis pos,
        # whether the first post-press command has been sent yet.
        pending: list[dict] = []
        last_loop = time.perf_counter()

        while not kb.quit:
            now = time.perf_counter()
            dt = now - last_loop
            last_loop = now

            state = drain_latest_state(recv_sock, state) or state
            held = kb.held()

            # Start a measurement on each fresh movement-key press.
            for name, t_press in kb.drain_press_events():
                pending.append({
                    "key": name,
                    "t_press": t_press,
                    "base_axis": state.pos[axis],
                    "t_cmd": None,
                })

            # Velocity command from held keys (opposing keys cancel).
            v = 0.0
            if args.left_key.lower() in held:
                v += left_dir * speed
            if args.right_key.lower() in held:
                v += right_dir * speed

            # Integrate the target along the axis, clamped to the travel window.
            target[axis] += v * dt
            target[axis] = max(start_axis - args.max_travel_m, min(start_axis + args.max_travel_m, target[axis]))

            send_command(send_sock, controller, state, target, args.yaw)
            t_cmd = time.perf_counter()

            # Resolve pending latency measurements.
            still_pending: list[dict] = []
            for m in pending:
                if m["t_cmd"] is None and abs(v) > 0.0:
                    m["t_cmd"] = t_cmd  # first command carrying motion after this press
                moved = abs(state.pos[axis] - m["base_axis"])
                if moved >= move_thresh_m:
                    press_to_cmd = (m["t_cmd"] - m["t_press"]) * 1000.0 if m["t_cmd"] else float("nan")
                    press_to_move = (state.recv_perf - m["t_press"]) * 1000.0
                    print(f"[latency] key '{m['key']}': press->cmd {press_to_cmd:6.1f} ms | "
                          f"press->robot-moving {press_to_move:6.1f} ms  (moved {moved * 1000:.2f} mm)")
                    if log_writer is not None:
                        log_writer.writerow([m["key"], args.axis, f"{press_to_cmd:.1f}", f"{press_to_move:.1f}",
                                             time.strftime("%Y-%m-%dT%H:%M:%S")])
                        log_file.flush()
                    continue  # done, drop it
                # Give up on a stale measurement after 3 s (key tapped, no motion).
                if now - m["t_press"] < 3.0:
                    still_pending.append(m)
            pending = still_pending

            sleep_left = dt_target - (time.perf_counter() - now)
            if sleep_left > 0:
                time.sleep(sleep_left)

        print("Quit: holding final position.")
    finally:
        listener.stop()
        recv_sock.close()
        send_sock.close()
        if log_file is not None:
            log_file.close()


if __name__ == "__main__":
    main()
