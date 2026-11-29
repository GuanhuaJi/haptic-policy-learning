#!/usr/bin/env python3
"""Open-loop replay of a recorded episode's trajectory to the FANUC.

For collection episodes, reads robot_control.csv and re-sends the logged target
trajectory. For policy deployment episodes, falls back to the executed pose
history in robot_force.csv (curr_x_m/curr_y_m/curr_z_m/yaw_deg). Both use
the exact same control path used during collection and policy deployment:
FANUCController.fanucXYZYawConverter (live-force admittance) -> UDP to the RTOS.

Use this to check the robot/pipeline independently of any learned policy: if the
replay reproduces the drawing but the policy does not, the fault is the policy;
if even the replay fails, the fault is upstream (robot, frame, calibration).

Only cmd_sent==1 collection rows are replayed. Every robot_force.csv row is
used because deployment logs contain only samples captured while the policy
runner is active. Timing follows t_perf_ns so motion runs at the original speed
(scale with --speed).

Safety: on start the gripper is moved from its current pose to the first target
over --approach-time-s so there is no initial jump; during replay any step whose
target jumps more than --max-step-m from the previous commanded target aborts.
"""
from __future__ import annotations

import argparse
import bisect
import csv
import json
import math
import socket
import struct
import sys
import time
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from fanucController import FANUCController
from recording.episode_recorder import RealSenseEpisodeRecorder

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

MIN_GRIPPER_YAW_DEG = -180.0
MAX_GRIPPER_YAW_DEG = 180.0


class ReplayComparisonViewer:
    """Recorded cameras above live cameras, synchronized to replay time."""

    WINDOW = "FANUC replay comparison"
    PANEL_SIZE = (480, 360)

    def __init__(self, episode_dir: Path, live_only: bool = False) -> None:
        self.episode_dir = episode_dir
        self.live_only = live_only
        self.window = "FANUC policy client" if live_only else self.WINDOW
        self.panel_size = (640, 480) if live_only else self.PANEL_SIZE
        self.recorder = RealSenseEpisodeRecorder(episode_dir / ".comparison_unused")
        self.recorder.start_background_polling()
        self.caps = {} if live_only else {
            name: cv2.VideoCapture(str(episode_dir / f"{name}.mp4"))
            for name in ("external", "wrist")
        }
        if not live_only and not all(cap.isOpened() for cap in self.caps.values()):
            self.close()
            raise RuntimeError(f"could not open recorded camera videos in {episode_dir}")
        self.frame_times = {} if live_only else {
            name: self._load_frame_times(episode_dir / f"{name}_frames.csv")
            for name in ("external", "wrist")
        }
        self.cached: dict[str, tuple[int, np.ndarray] | None] = {
            "external": None,
            "wrist": None,
        }
        cv2.namedWindow(self.window, cv2.WINDOW_NORMAL)
        if live_only:
            cv2.resizeWindow(self.window, 1280, 552)
        self.last_key = -1

    @staticmethod
    def _load_frame_times(path: Path) -> list[int]:
        with path.open(newline="") as fh:
            times = [int(row["t_capture_perf_ns"]) for row in csv.DictReader(fh)]
        if not times:
            raise ValueError(f"{path}: no frame timestamps")
        return times

    @staticmethod
    def _nearest_index(values: list[int], target: int) -> int:
        index = bisect.bisect_left(values, target)
        if index <= 0:
            return 0
        if index >= len(values):
            return len(values) - 1
        return index if values[index] - target < target - values[index - 1] else index - 1

    def _recorded_frame(self, name: str, target_ns: int) -> np.ndarray:
        index = self._nearest_index(self.frame_times[name], target_ns)
        cached = self.cached[name]
        if cached is not None and cached[0] == index:
            return cached[1].copy()
        cap = self.caps[name]
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError(f"failed reading {name}.mp4 frame {index}")
        self.cached[name] = (index, frame)
        return frame.copy()

    def _panel(self, frame: np.ndarray | None, label: str, color: tuple[int, int, int]) -> np.ndarray:
        width, height = self.panel_size
        if frame is None:
            panel = np.zeros((height, width, 3), dtype=np.uint8)
        else:
            panel = cv2.resize(frame, self.panel_size, interpolation=cv2.INTER_AREA)
        header_height = 46 if self.live_only else 34
        cv2.rectangle(panel, (0, 0), (width, header_height), (18, 20, 26), -1)
        font_scale = 0.76 if self.live_only else 0.62
        y = 31 if self.live_only else 24
        cv2.putText(panel, label, (16, y), cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, color, 2, cv2.LINE_AA)
        return panel

    def show(self, source_perf_ns: int, status: str) -> bool:
        live_external, live_wrist = self.recorder.latest_images()
        live = np.hstack([
            self._panel(live_external, "EXTERNAL", (103, 232, 153)),
            self._panel(live_wrist, "WRIST", (103, 232, 153)),
        ])
        if self.live_only:
            display = live
        else:
            recorded = np.hstack([
                self._panel(self._recorded_frame("external", source_perf_ns), "RECORDED D435", (80, 220, 255)),
                self._panel(self._recorded_frame("wrist", source_perf_ns), "RECORDED D405", (80, 220, 255)),
            ])
            display = np.vstack([recorded, live])
        footer_height = 72 if self.live_only else 54
        footer = np.full((footer_height, display.shape[1], 3), (20, 22, 29), dtype=np.uint8)
        if self.live_only:
            status = "INFERENCING" if status == "INFERENCING" else "READY"
            color = (103, 232, 153) if status == "READY" else (80, 200, 255)
            (text_width, text_height), _ = cv2.getTextSize(status, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
            x = (display.shape[1] - text_width) // 2
            y = (footer_height + text_height) // 2
            cv2.putText(footer, status, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                        0.9, color, 2, cv2.LINE_AA)
        else:
            cv2.putText(footer, status[:110], (12, 23), cv2.FONT_HERSHEY_SIMPLEX,
                        0.58, (235, 235, 235), 1, cv2.LINE_AA)
            cv2.putText(footer, "q / Esc: abort replay and close", (12, 45),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, (140, 145, 160), 1, cv2.LINE_AA)
        cv2.imshow(self.window, np.vstack([display, footer]))
        self.last_key = cv2.waitKey(1) & 0xFF
        return self.last_key not in (ord("q"), 27)

    def close(self) -> None:
        if hasattr(self, "recorder"):
            self.recorder.close()
        for cap in getattr(self, "caps", {}).values():
            cap.release()
        try:
            cv2.destroyWindow(self.window)
        except cv2.error:
            pass


def clamp_gripper_yaw(yaw_deg: float) -> float:
    return max(MIN_GRIPPER_YAW_DEG, min(MAX_GRIPPER_YAW_DEG, float(yaw_deg)))


def fanuc_euler_from_aim(yaw_rad: float, tilt_rad: float) -> tuple[float, float, float]:
    """Copy of the controller helper: RTOS command Euler [e0,e1,e2] that aims the
    gripper tilt_rad from straight-down, swept about vertical Z by yaw_rad."""
    cy, sy = math.cos(yaw_rad), math.sin(yaw_rad)
    ct, st = math.cos(tilt_rad), math.sin(tilt_rad)
    e0 = math.atan2(sy, cy * ct)
    e1 = math.atan2(cy * st, math.hypot(cy * ct, sy))
    e2 = math.atan2(-sy * st, -ct)
    return (e0, e1, e2)


class RobotState:
    __slots__ = ("x", "y", "z", "vx", "vy", "vz", "fx", "fy", "fz")

    def __init__(self) -> None:
        self.x = self.y = self.z = 0.0
        self.vx = self.vy = self.vz = 0.0
        self.fx = self.fy = self.fz = 0.0


def drain_latest_state(recv_sock: socket.socket, state: RobotState | None) -> RobotState | None:
    """Read every buffered RTOS packet and keep the newest."""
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
        s.x, s.y, s.z = float(u[0]), float(u[1]), float(u[2])
        s.vx, s.vy, s.vz = float(u[12]), float(u[13]), float(u[14])
        s.fx, s.fy, s.fz = float(u[18]), float(u[19]), float(u[20])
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
    raise RuntimeError(
        f"no RTOS state on {LOCAL_IP}:{LOCAL_RECV_PORT} within {timeout_s}s -- is the robot streaming?"
    )


def send_target(
    send_sock: socket.socket,
    controller: FANUCController,
    state: RobotState,
    gx: float,
    gy: float,
    gz: float,
    yaw_deg: float,
    fixed_euler: tuple[float, float, float] | None,
) -> None:
    udp_cmd = controller.fanucXYZYawConverter(
        gx, gy, gz, math.radians(yaw_deg),
        state.x, state.y, state.z,
        state.fx, state.fy, state.fz,
        state.vx, state.vy, state.vz,
        fixed_euler=fixed_euler,
    )
    send_sock.sendto(struct.pack(SEND_FORMAT, *udp_cmd), (SERVER_IP, SERVER_RECV_PORT))


def load_anchor(episode_dir: Path, explicit: Path | None) -> tuple[float, float, float, float]:
    """Return the (x_m, y_m, z_m, yaw_deg) start anchor. Defaults to anchor.json in
    the episode's parent batch directory (…/<batch>/anchor.json)."""
    path = explicit if explicit is not None else (episode_dir.parent / "anchor.json")
    if not path.is_file():
        raise FileNotFoundError(
            f"anchor.json not found at {path}; pass --anchor explicitly"
        )
    a = json.loads(path.read_text())
    try:
        return float(a["x_m"]), float(a["y_m"]), float(a["z_m"]), float(a["yaw_deg"])
    except KeyError as err:
        raise ValueError(f"{path}: missing key {err}; expected x_m/y_m/z_m/yaw_deg") from err


def load_rows(episode_dir: Path) -> list[dict[str, float]]:
    csv_path = episode_dir / "robot_control.csv"
    deployment_pose_fallback = not csv_path.is_file()
    if deployment_pose_fallback:
        csv_path = episode_dir / "robot_force.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"{episode_dir}: neither robot_control.csv nor robot_force.csv found"
        )
    rows: list[dict[str, float]] = []
    with csv_path.open(newline="") as fh:
        for r in csv.DictReader(fh):
            if not deployment_pose_fallback and int(float(r.get("cmd_sent", "0") or 0)) != 1:
                continue
            try:
                if deployment_pose_fallback:
                    tx, ty, tz, yaw = (
                        r["curr_x_m"], r["curr_y_m"], r["curr_z_m"], r["yaw_deg"]
                    )
                else:
                    tx, ty, tz, yaw = (
                        r["target_x_m"], r["target_y_m"], r["target_z_m"], r["target_yaw_deg"]
                    )
                rows.append(
                    {
                        "t_perf_ns": float(r["t_perf_ns"]),
                        "tx": float(tx),
                        "ty": float(ty),
                        "tz": float(tz),
                        "yaw": float(yaw),
                    }
                )
            except (KeyError, ValueError):
                continue
    if len(rows) < 2:
        qualifier = "pose-history" if deployment_pose_fallback else "cmd_sent==1"
        raise ValueError(f"{csv_path}: fewer than 2 {qualifier} rows to replay")
    return rows


def initial_path_speed(rows: list[dict[str, float]], reference_s: float) -> float:
    """Path-average translational speed over the first reference_s seconds."""
    start_ns = rows[0]["t_perf_ns"]
    cutoff_ns = start_ns + reference_s * 1e9
    distance_m = 0.0
    elapsed_s = 0.0
    for previous, current in zip(rows, rows[1:]):
        segment_start_ns = previous["t_perf_ns"]
        segment_end_ns = current["t_perf_ns"]
        if segment_start_ns >= cutoff_ns:
            break
        segment_ns = segment_end_ns - segment_start_ns
        if segment_ns <= 0:
            continue
        used_ns = min(segment_end_ns, cutoff_ns) - segment_start_ns
        fraction = max(0.0, min(1.0, used_ns / segment_ns))
        distance_m += math.dist(
            (previous["tx"], previous["ty"], previous["tz"]),
            (current["tx"], current["ty"], current["tz"]),
        ) * fraction
        elapsed_s += used_ns / 1e9
        if segment_end_ns >= cutoff_ns:
            break
    if elapsed_s <= 0 or distance_m <= 1e-6:
        raise ValueError("trajectory has no measurable translational motion in its initial reference window")
    return distance_m / elapsed_s


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "episode_dir", type=Path,
        help="recorded episode containing robot_control.csv or deployment robot_force.csv",
    )
    parser.add_argument("--anchor", type=Path, default=None,
                        help="anchor.json start pose (default: <episode_dir>/../anchor.json). The robot moves "
                             "to this anchor first, then plays the trajectory.")
    parser.add_argument("--speed", type=float, default=1.0, help="playback speed multiplier (1.0 = original speed)")
    parser.add_argument("--approach-time-s", type=float, default=3.0,
                        help="seconds to move from the current pose to the first target before replay")
    parser.add_argument("--approach-hz", type=float, default=30.0, help="command rate during the initial approach")
    parser.add_argument("--max-step-m", type=float, default=0.05,
                        help="abort if a replay target jumps more than this (m) from the previous target")
    parser.add_argument("--lock-yaw", type=float, default=None, metavar="DEG",
                        help="override the recorded target_yaw_deg with a fixed yaw for every step")
    parser.add_argument("--orient-aim", type=float, nargs=2, default=None, metavar=("YAW", "TILT"),
                        help="physically lock gripper orientation (deg) exactly like collection's --orient-aim; "
                             "pass the SAME values used when recording (e.g. 40 0)")
    parser.add_argument("--dry-run", action="store_true",
                        help="parse and print trajectory summary without opening sockets or moving the robot")
    parser.add_argument(
        "--compare-video", action="store_true",
        help="show synchronized recorded D435/D405 above the current live camera feeds",
    )
    parser.add_argument(
        "--live-video", action="store_true",
        help="show only the current live D435 and D405 camera feeds",
    )
    parser.add_argument("--repeat", action="store_true",
                        help="after replay, return to the first target and wait for Enter/Space to replay again")
    parser.add_argument("--return-reference-s", type=float, default=1.0, metavar="SECONDS",
                        help="derive return speed from path-average speed during this initial interval (default: 1.0)")
    parser.add_argument("--return-speed-mm-s", type=float, default=None, metavar="MM_PER_SECOND",
                        help="explicit repeat-mode return speed; overrides --return-reference-s")
    args = parser.parse_args()

    rows = load_rows(args.episode_dir)
    duration_s = (rows[-1]["t_perf_ns"] - rows[0]["t_perf_ns"]) / 1e9
    if args.return_speed_mm_s is not None and args.return_speed_mm_s <= 0:
        parser.error("--return-speed-mm-s must be greater than zero")
    return_speed_m_s = None
    if args.repeat:
        return_speed_m_s = (
            args.return_speed_mm_s / 1000.0
            if args.return_speed_mm_s is not None
            else initial_path_speed(rows, args.return_reference_s)
        )
    anchor = load_anchor(args.episode_dir, args.anchor)

    fixed_euler = None
    if args.orient_aim is not None:
        fixed_euler = fanuc_euler_from_aim(math.radians(args.orient_aim[0]), math.radians(args.orient_aim[1]))

    print(f"Episode:        {args.episode_dir}")
    row_source = "cmd_sent==1 targets" if (args.episode_dir / "robot_control.csv").is_file() else "executed pose history"
    print(f"Replay rows:    {len(rows)} ({row_source})")
    print(f"Original dur:   {duration_s:.2f} s  ->  replay {duration_s / max(args.speed, 1e-6):.2f} s "
          f"(speed x{args.speed})")
    print(f"Anchor start:   ({anchor[0]:.4f}, {anchor[1]:.4f}, {anchor[2]:.4f}) yaw {anchor[3]:.2f}")
    print(f"Traj first tgt: ({rows[0]['tx']:.4f}, {rows[0]['ty']:.4f}, {rows[0]['tz']:.4f}) yaw {rows[0]['yaw']:.2f}")
    print(f"Target end:     ({rows[-1]['tx']:.4f}, {rows[-1]['ty']:.4f}, {rows[-1]['tz']:.4f}) yaw {rows[-1]['yaw']:.2f}")
    if return_speed_m_s is not None:
        return_source = (
            "explicit override"
            if args.return_speed_mm_s is not None
            else f"trajectory's first {args.return_reference_s:.2f} s path average"
        )
        print(f"Return speed:   {return_speed_m_s * 1000:.2f} mm/s ({return_source})")
    if args.lock_yaw is not None:
        print(f"Yaw LOCKED to:  {args.lock_yaw:.2f} deg (recorded yaw ignored)")
    if fixed_euler is not None:
        print(f"Orient locked:  --orient-aim {args.orient_aim[0]} {args.orient_aim[1]} "
              f"-> euler {tuple(round(e, 4) for e in fixed_euler)} rad")

    # Guard against big jumps within the recorded target trajectory.
    max_jump = 0.0
    for a, b in zip(rows, rows[1:]):
        max_jump = max(max_jump, math.dist((a["tx"], a["ty"], a["tz"]), (b["tx"], b["ty"], b["tz"])))
    print(f"Max target step between consecutive rows: {max_jump * 1000:.1f} mm "
          f"(abort threshold {args.max_step_m * 1000:.0f} mm)")

    if args.dry_run:
        print("dry-run: not sending anything")
        return

    viewer = (
        ReplayComparisonViewer(args.episode_dir, live_only=args.live_video)
        if args.compare_video or args.live_video
        else None
    )

    def show_comparison(source_perf_ns: int, status: str) -> None:
        if viewer is not None and not viewer.show(source_perf_ns, status):
            raise KeyboardInterrupt

    def yaw_of(row: dict[str, float]) -> float:
        return clamp_gripper_yaw(args.lock_yaw if args.lock_yaw is not None else row["yaw"])

    controller = FANUCController()
    controller.resetBackDriveLock()

    recv_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    recv_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    recv_sock.bind((LOCAL_IP, LOCAL_RECV_PORT))
    recv_sock.setblocking(False)
    send_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    send_sock.bind((LOCAL_IP, LOCAL_SEND_PORT))

    try:
        state = wait_for_state(recv_sock)
        print(f"RTOS state OK: current EEF ({state.x:.4f}, {state.y:.4f}, {state.z:.4f}) m")

        anchor_pos = (anchor[0], anchor[1], anchor[2])
        # Yaw held during the approach: the fixed lock if given, else the anchor yaw.
        approach_yaw = clamp_gripper_yaw(args.lock_yaw if args.lock_yaw is not None else anchor[3])
        approach_dist = math.dist((state.x, state.y, state.z), anchor_pos)
        print(f"Approach to ANCHOR: {approach_dist * 1000:.1f} mm over {args.approach_time_s:.1f} s")
        if viewer is None:
            input("Press Enter to START (Ctrl-C to abort)...")
        else:
            while True:
                state = drain_latest_state(recv_sock, state) or state
                show_comparison(int(rows[0]["t_perf_ns"]), "READY")
                if viewer.last_key in (10, 13, 32):
                    break
                time.sleep(1.0 / max(args.approach_hz, 1e-6))

        # --- Phase 1: smooth approach from the current pose to the ANCHOR pose.
        def linear_move(dst: tuple[float, float, float], yaw_deg: float, seconds: float) -> None:
            nonlocal state
            src = (state.x, state.y, state.z)
            n = max(1, int(seconds * args.approach_hz))
            step_dt = 1.0 / max(args.approach_hz, 1e-6)
            for i in range(1, n + 1):
                a = i / n
                state = drain_latest_state(recv_sock, state) or state
                gx = src[0] + (dst[0] - src[0]) * a
                gy = src[1] + (dst[1] - src[1]) * a
                gz = src[2] + (dst[2] - src[2]) * a
                send_target(send_sock, controller, state, gx, gy, gz, yaw_deg, fixed_euler)
                show_comparison(int(rows[0]["t_perf_ns"]), "INFERENCING")
                time.sleep(step_dt)

        linear_move(anchor_pos, approach_yaw, args.approach_time_s)

        # Bridge the (usually few-mm) gap from the anchor to the first recorded
        # target so the paced replay starts exactly where the recording did.
        first = (rows[0]["tx"], rows[0]["ty"], rows[0]["tz"])
        gap = math.dist(anchor_pos, first)
        if gap > 1e-4:
            print(f"Anchor -> first target bridge: {gap * 1000:.1f} mm")
            linear_move(first, yaw_of(rows[0]), min(args.approach_time_s, max(0.5, gap / 0.02)))

        # --- Phase 2: replay, optionally return, and wait for the next run.
        run_number = 1
        while True:
            print(f"Rollout {run_number} started." if args.live_video else
                  f"Replaying trajectory (run {run_number})...")
            t0_csv = rows[0]["t_perf_ns"]
            t0_wall = time.perf_counter()
            last_gui_at = 0.0
            prev_target = first
            for idx, row in enumerate(rows):
                target = (row["tx"], row["ty"], row["tz"])
                jump = math.dist(prev_target, target)
                if jump > args.max_step_m:
                    send_target(send_sock, controller, state, *prev_target, yaw_of(rows[idx - 1]), fixed_euler)
                    raise RuntimeError(
                        f"ABORT at row {idx}: target jumped {jump * 1000:.1f} mm > "
                        f"{args.max_step_m * 1000:.0f} mm (holding previous target)"
                    )
                target_rel = (row["t_perf_ns"] - t0_csv) / 1e9 / max(args.speed, 1e-6)
                while True:
                    state = drain_latest_state(recv_sock, state) or state
                    elapsed = time.perf_counter() - t0_wall
                    if viewer is not None and elapsed - last_gui_at >= 1.0 / 30.0:
                        source_ns = int(t0_csv + elapsed * max(args.speed, 1e-6) * 1e9)
                        replay_duration = duration_s / max(args.speed, 1e-6)
                        show_comparison(
                            source_ns,
                            "INFERENCING" if args.live_video else
                            f"RUN {run_number} REPLAYING: {min(elapsed / max(replay_duration, 1e-6), 1.0) * 100:.1f}%",
                        )
                        last_gui_at = elapsed
                    if elapsed >= target_rel:
                        break
                    time.sleep(0.0005)
                send_target(send_sock, controller, state, target[0], target[1], target[2], yaw_of(row), fixed_euler)
                prev_target = target
                if not args.live_video and idx % 200 == 0:
                    print(f"  row {idx}/{len(rows)}  t={target_rel:.2f}s  "
                          f"target=({target[0]:.3f},{target[1]:.3f},{target[2]:.3f})")
            print(f"Rollout {run_number} finished." if args.live_video else
                  f"Replay run {run_number} complete.")
            if not args.repeat:
                if viewer is not None:
                    while viewer.show(int(rows[-1]["t_perf_ns"]), "REPLAY COMPLETE: q / Esc to close"):
                        time.sleep(1.0 / 30.0)
                break

            return_distance = math.dist(prev_target, first)
            effective_return_speed = return_speed_m_s * max(args.speed, 1e-6)
            return_seconds = return_distance / effective_return_speed
            print(f"Returning to trajectory start: {return_distance * 1000:.1f} mm over "
                  f"{return_seconds:.2f} s at {effective_return_speed * 1000:.2f} mm/s")
            src = prev_target
            start_yaw = yaw_of(rows[-1])
            end_yaw = yaw_of(rows[0])
            yaw_delta = (end_yaw - start_yaw + 180.0) % 360.0 - 180.0
            n = max(1, int(return_seconds * args.approach_hz))
            step_dt = return_seconds / n
            for i in range(1, n + 1):
                fraction = i / n
                state = drain_latest_state(recv_sock, state) or state
                target = tuple(src[j] + (first[j] - src[j]) * fraction for j in range(3))
                return_yaw = clamp_gripper_yaw(start_yaw + yaw_delta * fraction)
                send_target(send_sock, controller, state, *target, return_yaw, fixed_euler)
                show_comparison(int(rows[0]["t_perf_ns"]), "INFERENCING")
                time.sleep(step_dt)

            print("At trajectory start. Press Enter/Space in the GUI for the next replay; q/Esc stops.")
            if viewer is None:
                input("Press Enter to replay again (Ctrl-C to stop)...")
            else:
                while True:
                    state = drain_latest_state(recv_sock, state) or state
                    send_target(send_sock, controller, state, *first, end_yaw, fixed_euler)
                    show_comparison(int(rows[0]["t_perf_ns"]), "READY")
                    if viewer.last_key in (10, 13, 32):
                        break
                    time.sleep(1.0 / max(args.approach_hz, 1e-6))
            run_number += 1
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    finally:
        recv_sock.close()
        send_sock.close()
        if viewer is not None:
            viewer.close()


if __name__ == "__main__":
    main()
