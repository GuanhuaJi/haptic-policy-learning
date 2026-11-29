import argparse
import csv
import json
import math
import os
import shlex
import signal
import socket
import struct
import subprocess
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from fanucController import FANUCController
from recording.robot_episode_logger import RobotEpisodeLogger
from teleop_protocol import VERSION_TAG_UPLINK, parse_uplink


DOUBLE_SIZE_BYTES = struct.calcsize("<d")

# RTOS -> Ubuntu packet layout (24 doubles; matches UDP_Receive_test.py):
#   [0:3]   end-effector position (m)            -- x, y, z  (CONFIRMED)
#   [3:12]  (orientation block; semantics not fixed yet, so this controller
#            does NOT read yaw from here)
#   [12:15] end-effector linear velocity (m/s)   -- Vx, Vy, Vz
#           (13th, 14th, 15th doubles in the packet)
#   [15:18] (remaining slots; semantics not fixed yet)
#   [18:24] force/torque readings (Fx, Fy, Fz, Tx, Ty, Tz)  -- diagnostic
#           only, not fed back into the controller
RECEIVED_VALUE_COUNT = 24
RECEIVED_FORMAT = f"<{RECEIVED_VALUE_COUNT}d"
RECEIVED_BYTES = struct.calcsize(RECEIVED_FORMAT)

# Ubuntu -> RTOS command: 30 doubles produced by
# FANUCController.fanucXYZYawConverter:
#   [0:3]   TCP desired position (m)         -- Gx, Gy, Gz
#   [3:6]   TCP desired Euler angles (rad)   -- yaw, 0, pi
#   [6:12]  TCP desired velocities           -- zeros
#   [12:18] Kp gains
#   [18:24] Kd gains
#   [24:27] Mass
#   [27:30] Inertia
SEND_VALUE_COUNT = 30
SEND_FORMAT = f"<{SEND_VALUE_COUNT}d"

PRINT_INTERVAL_SECONDS = 1.0

# Target control rate, used to label the measured Hz in the status print.
TARGET_RATE_HZ = 100.0

# Main-loop pacing when RTOS state is silent: recv_sock blocks at most this
# long. On timeout the loop skips computation/IK/send/CSV and only refreshes
# the Windows-pose status print, so the user can see live updates without
# spending CPU on stale-state control.
RTOS_RECV_TIMEOUT_SECONDS = 0.1

# --- Network Configuration (fixed) ---
LOCAL_IP = "192.168.1.201"
LOCAL_RECV_PORT = 57831
LOCAL_SEND_PORT = 57832

SERVER_IP = "192.168.1.100"
SERVER_SEND_PORT = 3829     # RTOS port that sends state packets
SERVER_RECV_PORT = 3828    # RTOS port that receives joint commands

# Windows -> Ubuntu pose stream. Wire format is one ASCII line per UDP
# packet with either six, eight, or twelve comma-separated values:
#
#   t_sec, x_mm, y_mm, z_mm, roll_deg, valid
#   t_sec, x_mm, y_mm, z_mm, roll_deg, valid, GripOpen, GripClose
#   t_sec, x_mm, y_mm, z_mm, roll_deg, valid, GripOpen, GripClose, speed, current, grasp_step_mm, contact_threshold
#
# Position is in mm; roll_deg is in degrees in [-180, +180]; `valid` is
# a 0/1 flag. Optional GripOpen / GripClose are 0/1 trigger flags from the
# Windows side. Optional speed/current/grasp_step/contact_threshold fields
# override the default gripper parameters only for the command triggered by
# that packet, if the received values are within valid ranges. The Windows x / y / z values are added as offsets to the
# nominal Cartesian target (`--gx`, `--gy`, `--gz`) and roll_deg is added
# to `--yaw`. The joint command is sent to the RTOS only when valid==1
# (computation, CSV logging, and display still happen on valid==0 so the
# state remains visible).
#
# Bind to 0.0.0.0 (matches 2-receiver-from-windows.sh); binding to a
# specific interface IP can silently miss packets depending on routing /
# multi-homing.
WINDOWS_BIND_IP = "0.0.0.0"
WINDOWS_BIND_PORT = 9000
WINDOWS_BUFFER_SIZE = 2048
WINDOWS_RECV_TIMEOUT_SECONDS = 0.5
WINDOWS_FIELD_COUNT_LEGACY = 6
WINDOWS_FIELD_COUNT_EXTENDED = 8
WINDOWS_FIELD_COUNT_GRIPPER_CONFIG = 12

# Ubuntu -> Windows pose+F/T echo. After each RTOS state packet, the
# controller converts the EE position from meters to millimeters and
# forwards it to Windows together with force/torque as a single ASCII CSV line:
#
#   t_sec, x_mm, y_mm, z_mm, roll_deg, valid, Fx, Fy, Fz, Tx, Ty, Tz\n
#
# t_sec is seconds since the controller started, roll_deg echoes the last
# commanded yaw (RTOS yaw is not trusted), and valid mirrors the Windows pedal
# flag. Fx/Fy/Fz can be optionally corrected by subtracting a yaw-dependent
# camera-wire force before being sent to Windows haptics; Tx/Ty/Tz are passed
# through from the RTOS state packet.
WINDOWS_DEST_IP = "192.168.1.20"
WINDOWS_DEST_PORT = 9001

# Camera recorder UI -> robot controller recording handshake.
ROBOT_RECORD_HOST = "127.0.0.1"
ROBOT_RECORD_PORT = 9300

# Startup port-clear behaviour
PORT_KILL_GRACE_SECONDS = 2.0
MIN_GRIPPER_YAW_DEG = -180.0
MAX_GRIPPER_YAW_DEG = 180.0


GRIPPER_CONTROL_SCRIPT = Path(__file__).resolve().parent / "control_gripper" / "test-gripper-controller.py"
GRIPPER_DEFAULT_SPEED_MM_S = 80.0
GRIPPER_DEFAULT_CURRENT_A = 0.40
GRIPPER_DEFAULT_OPEN_POSITION_MM = 130.0
GRIPPER_DEFAULT_CLOSE_POSITION_MM = 0.0
GRIPPER_DEFAULT_GRASP_STEP_MM = 5.0
GRIPPER_DEFAULT_CONTACT_THRESHOLD_A = 0.05
GRIPPER_DEFAULT_MOTION_SETTLE_SEC = 0.10
GRIPPER_MIN_SPEED_MM_S = 1.0
GRIPPER_MAX_SPEED_MM_S = 200.0
GRIPPER_MIN_CURRENT_A = 0.0
GRIPPER_MAX_CURRENT_A = 2.0
GRIPPER_MIN_POSITION_MM = 0.0
GRIPPER_MAX_POSITION_MM = 130.0

GRIPPER_TRIGGER_BASE_COMMAND = [
    "python3",
    str(GRIPPER_CONTROL_SCRIPT),
    "--no-sudo",
    "--enable-motor",
]


def _validated_gripper_value(value, minimum, maximum):
    if value is None:
        return None
    value = float(value)
    if minimum <= value <= maximum:
        return value
    return None



def resolve_gripper_runtime_config(pose):
    speed = _validated_gripper_value(pose.grip_speed_mm_s, GRIPPER_MIN_SPEED_MM_S, GRIPPER_MAX_SPEED_MM_S)
    current = _validated_gripper_value(pose.grip_current_a, GRIPPER_MIN_CURRENT_A, GRIPPER_MAX_CURRENT_A)
    grasp_step = _validated_gripper_value(pose.grip_grasp_step_mm, 0.001, GRIPPER_MAX_POSITION_MM)
    threshold = _validated_gripper_value(pose.grip_contact_threshold_a, 0.0, GRIPPER_MAX_CURRENT_A)
    return {
        "speed_mm_s": GRIPPER_DEFAULT_SPEED_MM_S if speed is None else speed,
        "current_a": GRIPPER_DEFAULT_CURRENT_A if current is None else current,
        "grasp_step_mm": GRIPPER_DEFAULT_GRASP_STEP_MM if grasp_step is None else grasp_step,
        "contact_threshold_a": GRIPPER_DEFAULT_CONTACT_THRESHOLD_A if threshold is None else threshold,
    }



def build_gripper_open_command(pose):
    config = resolve_gripper_runtime_config(pose)
    return GRIPPER_TRIGGER_BASE_COMMAND + [
        "--speed",
        f"{config['speed_mm_s']}",
        "--current",
        f"{config['current_a']}",
        "--motion-settle-sec",
        f"{GRIPPER_DEFAULT_MOTION_SETTLE_SEC}",
        "--position",
        f"{GRIPPER_DEFAULT_OPEN_POSITION_MM}",
        "--no-loop",
    ]



def build_gripper_close_command(pose, close_position_mm=GRIPPER_DEFAULT_CLOSE_POSITION_MM):
    config = resolve_gripper_runtime_config(pose)
    return GRIPPER_TRIGGER_BASE_COMMAND + [
        "--speed",
        f"{config['speed_mm_s']}",
        "--current",
        f"{config['current_a']}",
        "--motion-settle-sec",
        f"{GRIPPER_DEFAULT_MOTION_SETTLE_SEC}",
        "--open-position",
        f"{GRIPPER_DEFAULT_OPEN_POSITION_MM}",
        "--close-position",
        f"{close_position_mm}",
        "--grasp-soft",
        "--grasp-step-mm",
        f"{config['grasp_step_mm']}",
        "--contact-current-threshold",
        f"{config['contact_threshold_a']}",
        "--close-only",
    ]


def clamp_gripper_yaw(yaw_deg):
    return max(MIN_GRIPPER_YAW_DEG, min(MAX_GRIPPER_YAW_DEG, float(yaw_deg)))


def fanuc_euler_from_aim(yaw_rad, tilt_rad):
    """RTOS command Euler triple [e0, e1, e2] (rad) that aims the gripper by
    tilting it `tilt_rad` away from straight-down and sweeping that tilt about
    the VERTICAL base Z axis by `yaw_rad` (azimuth).

    It realizes R = Rz(yaw) @ Ry(tilt) @ Rx(pi) under the RTOS convention
    R = Rx(-e2) @ Ry(-e1) @ Rz(-e0) (pinned in commit 76c829c). Decoupled:
    `tilt` sets how far from vertical the gripper points and `yaw` sets which
    horizontal direction it points toward -- yaw=0 -> -x, +yaw sweeps
    -x -> -y -> +x; tilt=0 -> straight down.

    NOTE: near-vertical (small tilt) yaw and a tool-axis spin become the same
    motion (spherical singularity at the pole), which is why yaw and a "roll"
    knob feel identical. Use --orient-tiltxy when you need three genuinely
    independent knobs (tilt-about-X, tilt-about-Y, spin).

    This differs from feeding e0 directly: e0 alone only spins the tool axis
    and does NOT move the facing direction, which is why setting "yaw" and a
    tilt separately via --orient-euler gives the wrong direction. Here yaw
    actually rotates the facing direction about vertical.
    """
    cy, sy = math.cos(yaw_rad), math.sin(yaw_rad)
    ct, st = math.cos(tilt_rad), math.sin(tilt_rad)
    # M = R^T = Rz(e0) Ry(e1) Rx(e2) (standard ZYX yaw-pitch-roll), decomposed.
    e0 = math.atan2(sy, cy * ct)
    e1 = math.atan2(cy * st, math.hypot(cy * ct, sy))
    e2 = math.atan2(-sy * st, -ct)
    return (e0, e1, e2)


def fanuc_euler_from_tiltxy(tiltx_rad, tilty_rad, spin_rad=0.0):
    """RTOS command Euler triple [e0, e1, e2] (rad) for THREE genuinely
    independent, intuitive knobs -- the recommended way to fully lock a
    near-vertical gripper without the yaw/roll degeneracy of --orient-aim:

      tiltx = tilt about the base X axis (deg->rad), leans toward +y
      tilty = tilt about the base Y axis, leans toward -x
      spin  = rotation about the gripper's own pointing (approach) axis

    Realizes R = Rx(tiltx) @ Ry(tilty) @ Rx(pi) @ Rz(spin) under the RTOS
    convention R = Rx(-e2) @ Ry(-e1) @ Rz(-e0) (pinned in commit 76c829c).
    `spin` never moves the approach direction (it only rolls the gripper about
    the axis it points along), and the two tilts set the approach direction --
    so all three are decoupled everywhere except the trivial exactly-vertical
    pole. Baseline (0,0,0) = straight down = Euler [0,0,180].
    """
    R = _matmul3(
        _matmul3(_matmul3(_rot_x(tiltx_rad), _rot_y(tilty_rad)), _rot_x(math.pi)),
        _rot_z(spin_rad),
    )
    M = _transpose3(R)
    e0 = math.atan2(M[1][0], M[0][0])
    e1 = math.atan2(-M[2][0], math.hypot(M[0][0], M[1][0]))
    e2 = math.atan2(M[2][1], M[2][2])
    return (e0, e1, e2)


def _rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return [[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]]


def _rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]


def _rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]


def _matmul3(A, B):
    return [[sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def _transpose3(A):
    return [[A[j][i] for j in range(3)] for i in range(3)]


def _matvec3(A, v):
    return [sum(A[i][k] * v[k] for k in range(3)) for i in range(3)]


def rotation_from_fanuc_euler(e0, e1, e2):
    """Tool->base rotation R = Rx(-e2) @ Ry(-e1) @ Rz(-e0) for the RTOS command
    Euler triple (rad), the convention pinned in commit 76c829c (residual
    <0.11 deg). The columns of R are the tool/sensor axes expressed in the base
    frame, so a vector measured in the tool (force-sensor) frame maps to the
    base frame as R @ v.
    """
    return _matmul3(_matmul3(_rot_x(-e2), _rot_y(-e1)), _rot_z(-e0))


def wrap_degrees(angle_deg):
    return (float(angle_deg) + 180.0) % 360.0 - 180.0


def normalize_compensation_yaw(angle_deg):
    angle_deg = float(angle_deg)
    if MIN_GRIPPER_YAW_DEG <= angle_deg <= MAX_GRIPPER_YAW_DEG:
        return angle_deg
    yaw = wrap_degrees(angle_deg)
    if yaw == -180.0 and angle_deg > 0:
        return 180.0
    return yaw


class WireForceCompensator:
    def __init__(self, table):
        if len(table) < 1:
            raise ValueError("wire force compensation table is empty")

        rows = sorted(
            (
                (
                    normalize_compensation_yaw(row["yaw_deg"]),
                    tuple(float(v) for v in row["wire_force_mean_N"]),
                )
                for row in table
            ),
            key=lambda item: item[0],
        )
        self._yaw = [row[0] for row in rows]
        self._force = [row[1] for row in rows]

    @classmethod
    def from_json(cls, path):
        path = Path(path).expanduser().resolve()
        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        table = payload.get("compensation_table")
        if not isinstance(table, list):
            raise ValueError(f"{path} does not contain compensation_table")
        return cls(table)

    def force_at(self, yaw_deg):
        if len(self._yaw) == 1:
            return self._force[0]

        yaw = normalize_compensation_yaw(yaw_deg)
        if yaw <= self._yaw[0]:
            return self._force[0]
        if yaw >= self._yaw[-1]:
            return self._force[-1]

        for i in range(1, len(self._yaw)):
            y0 = self._yaw[i - 1]
            y1 = self._yaw[i]
            if yaw <= y1:
                alpha = (yaw - y0) / max(1e-9, y1 - y0)
                f0 = self._force[i - 1]
                f1 = self._force[i]
                return tuple(f0[j] + (f1[j] - f0[j]) * alpha for j in range(3))

        return self._force[-1]

    def corrected(self, yaw_deg, fx, fy, fz):
        wire_fx, wire_fy, wire_fz = self.force_at(yaw_deg)
        return (
            float(fx) - wire_fx,
            float(fy) - wire_fy,
            float(fz) - wire_fz,
            wire_fx,
            wire_fy,
            wire_fz,
        )


class ForceVectorPlotter:
    def __init__(self, *, source, limit_n, update_hz):
        self.source = source
        self.limit_n = max(1.0, float(limit_n))
        self.update_period_s = 1.0 / max(1e-6, float(update_hz))
        self._lock = threading.Lock()
        self._force = (0.0, 0.0, 0.0)
        self._yaw_deg = 0.0
        self._updated_at = 0.0
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._thread.start()

    def update(self, fx, fy, fz, yaw_deg):
        with self._lock:
            self._force = (float(fx), float(fy), float(fz))
            self._yaw_deg = float(yaw_deg)
            self._updated_at = time.time()

    def stop(self):
        self._stop_event.set()
        self._thread.join(timeout=1.0)

    def _snapshot(self):
        with self._lock:
            return self._force, self._yaw_deg, self._updated_at

    @staticmethod
    def _project(point, *, center, scale):
        x, y, z = point
        px = center[0] + scale * (x - 0.55 * y)
        py = center[1] - scale * (z + 0.35 * y)
        return int(round(px)), int(round(py))

    @staticmethod
    def _draw_arrow(cv2, image, p0, p1, color, thickness=2):
        cv2.arrowedLine(image, p0, p1, color, thickness, line_type=cv2.LINE_AA, tipLength=0.08)

    def _run(self):
        try:
            import cv2
            import numpy as np
        except Exception as error:
            print(f"[force-viewer] OpenCV unavailable: {error}")
            return

        window_name = "FANUC force vector"
        try:
            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(window_name, 900, 720)

            while not self._stop_event.is_set():
                (fx, fy, fz), yaw_deg, updated_at = self._snapshot()
                magnitude = math.sqrt(fx * fx + fy * fy + fz * fz)
                age_s = max(0.0, time.time() - updated_at) if updated_at else float("nan")

                image = np.zeros((720, 900, 3), dtype=np.uint8)
                image[:] = (18, 18, 18)
                center = (450, 405)
                scale = 250.0 / self.limit_n
                limit = self.limit_n

                axes = [
                    ((limit, 0.0, 0.0), (80, 180, 255), "Fx"),
                    ((0.0, limit, 0.0), (120, 220, 120), "Fy"),
                    ((0.0, 0.0, limit), (255, 170, 90), "Fz"),
                ]
                origin = self._project((0.0, 0.0, 0.0), center=center, scale=scale)
                cv2.circle(image, origin, 5, (230, 230, 230), -1, lineType=cv2.LINE_AA)

                for axis, color, label in axes:
                    p_pos = self._project(axis, center=center, scale=scale)
                    p_neg = self._project(tuple(-v for v in axis), center=center, scale=scale)
                    cv2.line(image, p_neg, p_pos, (70, 70, 70), 1, lineType=cv2.LINE_AA)
                    self._draw_arrow(cv2, image, origin, p_pos, color, thickness=2)
                    cv2.putText(
                        image,
                        f"+{label}",
                        (p_pos[0] + 6, p_pos[1] - 6),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        color,
                        1,
                        cv2.LINE_AA,
                    )
                    cv2.putText(
                        image,
                        f"-{label}",
                        (p_neg[0] - 38, p_neg[1] + 16),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        (105, 105, 105),
                        1,
                        cv2.LINE_AA,
                    )

                clipped = False
                draw_fx, draw_fy, draw_fz = fx, fy, fz
                if magnitude > limit and magnitude > 1e-9:
                    clipped = True
                    ratio = limit / magnitude
                    draw_fx, draw_fy, draw_fz = fx * ratio, fy * ratio, fz * ratio
                force_end = self._project(
                    (draw_fx, draw_fy, draw_fz),
                    center=center,
                    scale=scale,
                )
                self._draw_arrow(cv2, image, origin, force_end, (40, 70, 255), thickness=4)
                cv2.circle(image, force_end, 6, (40, 70, 255), -1, lineType=cv2.LINE_AA)

                lines = [
                    f"{self.source.upper()} FORCE VIEWER",
                    f"Fx = {fx: .3f} N",
                    f"Fy = {fy: .3f} N",
                    f"Fz = {fz: .3f} N",
                    f"|F| = {magnitude: .3f} N",
                    f"yaw = {yaw_deg: .2f} deg",
                    f"age = {age_s: .2f} s",
                    f"axis limit = +/-{limit:.1f} N",
                ]
                if clipped:
                    lines.append("vector clipped to axis limit")
                for i, line in enumerate(lines):
                    color = (245, 245, 245) if i == 0 else (210, 210, 210)
                    cv2.putText(
                        image,
                        line,
                        (28, 42 + i * 31),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.68 if i == 0 else 0.58,
                        color,
                        2 if i == 0 else 1,
                        cv2.LINE_AA,
                    )

                cv2.putText(
                    image,
                    "press q in this window to close viewer",
                    (28, image.shape[0] - 26),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.52,
                    (150, 150, 150),
                    1,
                    cv2.LINE_AA,
                )

                cv2.imshow(window_name, image)
                key = cv2.waitKey(max(1, int(self.update_period_s * 1000))) & 0xFF
                if key in (ord("q"), 27):
                    break
        except Exception as error:
            print(f"[force-viewer] stopped: {error}")
        finally:
            try:
                cv2.destroyWindow(window_name)
            except Exception:
                pass


@dataclass
class AnchorReturnState:
    latest_pose: tuple[float, float, float] | None = None
    latest_yaw_deg: float = 0.0
    anchor_pose: tuple[float, float, float, float] | None = None
    returning: bool = False
    return_start_pose: tuple[float, float, float, float] | None = None
    return_start_perf_ns: int = 0
    return_duration_ns: int = 0

    def update_latest(self, x_m, y_m, z_m, yaw_deg):
        self.latest_pose = (float(x_m), float(y_m), float(z_m))
        self.latest_yaw_deg = clamp_gripper_yaw(yaw_deg)

    def set_anchor(self):
        if self.latest_pose is None:
            raise RuntimeError("no RTOS pose has been received yet")
        self.anchor_pose = (
            self.latest_pose[0],
            self.latest_pose[1],
            self.latest_pose[2],
            clamp_gripper_yaw(self.latest_yaw_deg),
        )
        return self.anchor_pose

    def load_anchor(self, x_m, y_m, z_m, yaw_deg):
        self.anchor_pose = (
            float(x_m),
            float(y_m),
            float(z_m),
            clamp_gripper_yaw(yaw_deg),
        )
        return self.anchor_pose

    def start_return(self, duration_s):
        if self.latest_pose is None:
            raise RuntimeError("no RTOS pose has been received yet")
        if self.anchor_pose is None:
            raise RuntimeError("anchor has not been set")
        duration_s = max(0.1, float(duration_s))
        self.return_start_pose = (
            self.latest_pose[0],
            self.latest_pose[1],
            self.latest_pose[2],
            clamp_gripper_yaw(self.latest_yaw_deg),
        )
        self.return_start_perf_ns = time.perf_counter_ns()
        self.return_duration_ns = int(duration_s * 1_000_000_000)
        self.returning = True
        return self.anchor_pose

    def cancel_return(self):
        was_returning = self.returning
        self.returning = False
        self.return_start_pose = None
        return was_returning

    def target(self):
        if not self.returning or self.return_start_pose is None or self.anchor_pose is None:
            return None, False

        elapsed_ns = time.perf_counter_ns() - self.return_start_perf_ns
        alpha = min(1.0, max(0.0, elapsed_ns / max(1, self.return_duration_ns)))
        sx, sy, sz, syaw = self.return_start_pose
        ax, ay, az, ayaw = self.anchor_pose
        # Return in two stages for safer clearance: first move only in Z until
        # reaching the anchor height, then translate in X/Y while holding that Z.
        if alpha <= 0.5:
            phase_alpha = alpha / 0.5
            target = (
                sx,
                sy,
                sz + (az - sz) * phase_alpha,
                clamp_gripper_yaw(syaw + (ayaw - syaw) * alpha),
            )
        else:
            phase_alpha = (alpha - 0.5) / 0.5
            target = (
                sx + (ax - sx) * phase_alpha,
                sy + (ay - sy) * phase_alpha,
                az,
                clamp_gripper_yaw(syaw + (ayaw - syaw) * alpha),
            )
        done = alpha >= 1.0
        if done:
            self.returning = False
            self.return_start_pose = None
        return target, done


def free_udp_port(port, label=""):
    """Kill any other process currently holding UDP <port>.

    Best-effort: uses `fuser -n udp <port>` to find holders, sends SIGTERM,
    waits briefly, then escalates to SIGKILL if needed. Skips the current
    process. Silently returns if `fuser` is unavailable or no holder exists.
    """
    try:
        result = subprocess.run(
            ["fuser", "-n", "udp", str(port)],
            capture_output=True,
            text=True,
            timeout=2.0,
        )
    except FileNotFoundError:
        return
    except subprocess.TimeoutExpired:
        return

    own_pid = os.getpid()
    pids = []
    for token in (result.stdout + " " + result.stderr).split():
        token = token.strip().rstrip("/c").rstrip("/")
        if token.isdigit():
            pid = int(token)
            if pid != own_pid and pid not in pids:
                pids.append(pid)

    if not pids:
        return

    tag = f" ({label})" if label else ""
    print(f"[startup] UDP port {port}{tag} held by PID(s) {pids} -- sending SIGTERM")
    remaining = []
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
            remaining.append(pid)
        except ProcessLookupError:
            pass
        except PermissionError as error:
            print(f"[startup] cannot signal PID {pid}: {error}")

    deadline = time.time() + PORT_KILL_GRACE_SECONDS
    while remaining and time.time() < deadline:
        time.sleep(0.1)
        still = []
        for pid in remaining:
            try:
                os.kill(pid, 0)
                still.append(pid)
            except ProcessLookupError:
                pass
        remaining = still

    for pid in remaining:
        print(f"[startup] PID {pid} still alive -- sending SIGKILL")
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except PermissionError as error:
            print(f"[startup] cannot SIGKILL PID {pid}: {error}")
    if pids:
        time.sleep(0.2)


@dataclass
class WindowsPose:
    t_sec: float = 0.0
    trace_frame: int = 0
    x_mm: float = 0.0
    y_mm: float = 0.0
    z_mm: float = 0.0
    roll_deg: float = 0.0
    valid: int = 0
    grip_open: int = 0
    grip_close: int = 0
    grip_speed_mm_s: float | None = None
    grip_current_a: float | None = None
    grip_grasp_step_mm: float | None = None
    grip_contact_threshold_a: float | None = None
    # TWIN1 absolute pen orientation (scalar-last); None on legacy yaw packets.
    qx: float | None = None
    qy: float | None = None
    qz: float | None = None
    qw: float | None = None
    received_count: int = 0
    # Number of UDP datagrams that arrived but were rejected because their
    # field count or numeric format did not match the expected layout. Useful
    # to detect silent format mismatches quickly.
    rejected_count: int = 0
    # Cumulative breakdown of `valid` so the user can tell at a glance
    # whether Windows ever asserts valid=1.
    valid_one_count: int = 0
    valid_zero_count: int = 0
    last_received_at: float = 0.0
    # Monotonic Ubuntu-clock timestamp captured immediately after recvfrom().
    # It is only compared with other perf_counter_ns values on this host.
    last_received_perf_ns: int = 0
    last_sender_ip: str = ""
    last_sender_port: int = 0
    last_raw: str = ""
    last_field_count: int = 0


class WindowsPoseListener:
    def __init__(self, bind_ip, bind_port):
        self._bind_ip = bind_ip
        self._bind_port = bind_port
        self._pose = WindowsPose()
        self._lock = threading.Lock()
        self._sock = None
        self._thread = None
        self._stop_event = threading.Event()
        self._first_packet_event = threading.Event()
        self._first_valid_one_event = threading.Event()
        self._rejected_count = 0
        self._valid_one_count = 0
        self._valid_zero_count = 0
        self._reject_warning_emitted = False
        self._twin1_warned = False
        self._gripper_events = deque()
        self._prev_grip_open = 0
        self._prev_grip_close = 0

    def start(self):
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.bind((self._bind_ip, self._bind_port))
        self._sock.settimeout(WINDOWS_RECV_TIMEOUT_SECONDS)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while not self._stop_event.is_set():
            try:
                data, addr = self._sock.recvfrom(WINDOWS_BUFFER_SIZE)
            except socket.timeout:
                continue
            except OSError:
                break

            received_perf_ns = time.perf_counter_ns()
            sender_ip, sender_port = addr
            try:
                message = data.decode("utf-8").strip()
            except UnicodeDecodeError:
                self._record_reject(sender_ip, sender_port, "(undecodable)", 0)
                continue

            parts = [part.strip() for part in message.split(",")]
            field_count = len(parts)

            parsed = parse_uplink(parts)
            if parsed is None:
                self._record_reject(sender_ip, sender_port, message, field_count)
                continue

            # TWIN1 carries an absolute quaternion and no single yaw. Driving the
            # full orientation (quaternion -> TCP pose) is NOT wired yet -- it is
            # blocked on the RTOS Euler convention and the joint alignment test.
            # Until then a TWIN1 packet drives position + gripper while yaw is
            # held: roll_deg=0 keeps the existing relative-yaw math pinned at the
            # latched base (no rotation). Legacy yaw packets are unchanged.
            is_twin1 = parsed["format"] == VERSION_TAG_UPLINK
            t_sec = parsed["t_sec"]
            trace_frame = int(parsed["trace_frame"])
            x_mm = parsed["x_mm"]
            y_mm = parsed["y_mm"]
            z_mm = parsed["z_mm"]
            roll_deg = 0.0 if parsed["roll_deg"] is None else parsed["roll_deg"]
            qx, qy, qz, qw = parsed["qx"], parsed["qy"], parsed["qz"], parsed["qw"]
            grip_speed_mm_s = parsed["grip_speed_mm_s"]
            grip_current_a = parsed["grip_current_a"]
            grip_grasp_step_mm = parsed["grip_grasp_step_mm"]
            grip_contact_threshold_a = parsed["grip_contact_threshold_a"]

            valid_int = int(parsed["valid"])
            grip_open_int = int(parsed["grip_open"])
            grip_close_int = int(parsed["grip_close"])
            if valid_int == 1:
                self._valid_one_count += 1
            else:
                self._valid_zero_count += 1

            if is_twin1 and not self._twin1_warned:
                self._twin1_warned = True
                print(
                    "[windows] TWIN1 uplink detected: position + gripper active; "
                    "full-orientation drive not wired yet (yaw held); legacy still supported."
                )

            with self._lock:
                self._pose = WindowsPose(
                    t_sec=t_sec,
                    trace_frame=trace_frame,
                    x_mm=x_mm,
                    y_mm=y_mm,
                    z_mm=z_mm,
                    roll_deg=roll_deg,
                    valid=valid_int,
                    grip_open=grip_open_int,
                    grip_close=grip_close_int,
                    grip_speed_mm_s=grip_speed_mm_s,
                    grip_current_a=grip_current_a,
                    grip_grasp_step_mm=grip_grasp_step_mm,
                    grip_contact_threshold_a=grip_contact_threshold_a,
                    qx=qx,
                    qy=qy,
                    qz=qz,
                    qw=qw,
                    received_count=self._pose.received_count + 1,
                    rejected_count=self._rejected_count,
                    valid_one_count=self._valid_one_count,
                    valid_zero_count=self._valid_zero_count,
                    last_received_at=time.time(),
                    last_received_perf_ns=received_perf_ns,
                    last_sender_ip=sender_ip,
                    last_sender_port=sender_port,
                    last_raw=message,
                    last_field_count=field_count,
                )
                if grip_open_int == 1 and grip_close_int == 1:
                    if self._prev_grip_open == 0 or self._prev_grip_close == 0:
                        self._gripper_events.append(("conflict", self._pose))
                else:
                    if grip_open_int == 1 and self._prev_grip_open == 0:
                        self._gripper_events.append(("open", self._pose))
                    if grip_close_int == 1 and self._prev_grip_close == 0:
                        self._gripper_events.append(("close", self._pose))
                self._prev_grip_open = grip_open_int
                self._prev_grip_close = grip_close_int

            if not self._first_packet_event.is_set():
                self._first_packet_event.set()
                print(
                    f"[windows] first packet received from "
                    f"{sender_ip}:{sender_port}: {message}"
                )

            if valid_int == 1 and not self._first_valid_one_event.is_set():
                self._first_valid_one_event.set()
                print(f"[windows] first valid=1 packet observed: {message}")

    def _record_reject(self, sender_ip, sender_port, message, field_count):
        self._rejected_count += 1
        with self._lock:
            self._pose = WindowsPose(
                t_sec=self._pose.t_sec,
                trace_frame=self._pose.trace_frame,
                x_mm=self._pose.x_mm,
                y_mm=self._pose.y_mm,
                z_mm=self._pose.z_mm,
                roll_deg=self._pose.roll_deg,
                valid=self._pose.valid,
                grip_open=self._pose.grip_open,
                grip_close=self._pose.grip_close,
                grip_speed_mm_s=self._pose.grip_speed_mm_s,
                grip_current_a=self._pose.grip_current_a,
                grip_grasp_step_mm=self._pose.grip_grasp_step_mm,
                grip_contact_threshold_a=self._pose.grip_contact_threshold_a,
                qx=self._pose.qx,
                qy=self._pose.qy,
                qz=self._pose.qz,
                qw=self._pose.qw,
                received_count=self._pose.received_count,
                rejected_count=self._rejected_count,
                valid_one_count=self._valid_one_count,
                valid_zero_count=self._valid_zero_count,
                last_received_at=self._pose.last_received_at,
                last_received_perf_ns=self._pose.last_received_perf_ns,
                last_sender_ip=sender_ip,
                last_sender_port=sender_port,
                last_raw=message,
                last_field_count=field_count,
            )
        if not self._reject_warning_emitted:
            self._reject_warning_emitted = True
            print(
                f"[windows] rejected packet from {sender_ip}:{sender_port} "
                f"(got {field_count} fields; expected legacy "
                f"{WINDOWS_FIELD_COUNT_LEGACY}/{WINDOWS_FIELD_COUNT_EXTENDED}/{WINDOWS_FIELD_COUNT_GRIPPER_CONFIG} "
                f"or a '{VERSION_TAG_UPLINK}' tagged line): "
                f"{message}"
            )

    def get(self):
        with self._lock:
            return self._pose

    def drain_gripper_events(self):
        with self._lock:
            events = list(self._gripper_events)
            self._gripper_events.clear()
            return events

    def stop(self):
        self._stop_event.set()
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
        if self._thread is not None:
            self._thread.join(timeout=1.0)


class GripperTriggerExecutor:
    def __init__(self, enabled):
        self._enabled = bool(enabled)
        self._lock = threading.Lock()
        self._busy = False
        self._holding = False

    def trigger(self, label, command):
        if not self._enabled:
            return False
        with self._lock:
            if self._busy:
                print(f"[gripper] trigger {label} ignored: command already running")
                return False
            if self._holding and label != "open":
                print(f"[gripper] trigger {label} ignored: gripper is latched closed until an open command succeeds")
                return False
            self._busy = True
        thread = threading.Thread(target=self._run, args=(label, list(command)), daemon=True)
        thread.start()
        return True

    def _run(self, label, command):
        completed = None
        try:
            print(f"[gripper] starting {label}: {shlex.join(command)}")
            completed = subprocess.run(command, check=False, capture_output=True, text=True)
            if completed.stdout:
                for line in completed.stdout.splitlines():
                    print(f"[gripper][stdout] {line}")
            if completed.stderr:
                for line in completed.stderr.splitlines():
                    print(f"[gripper][stderr] {line}")
            print(f"[gripper] {label} exit code: {completed.returncode}")
        except Exception as error:
            print(f"[gripper] {label} failed: {error}")
        finally:
            with self._lock:
                if completed is not None and completed.returncode == 0:
                    if label == "close":
                        self._holding = True
                    elif label == "open":
                        self._holding = False
                self._busy = False


def service_gripper_triggers(
    windows_listener, gripper_executor, enabled, close_position_mm
):
    events = windows_listener.drain_gripper_events()
    if not enabled:
        return
    for label, pose in events:
        if label == "conflict":
            print("[gripper] ignoring packet with both GripOpen=1 and GripClose=1")
        elif label == "open":
            gripper_executor.trigger("open", build_gripper_open_command(pose))
        elif label == "close":
            gripper_executor.trigger(
                "close", build_gripper_close_command(pose, close_position_mm)
            )


class ControlCsvLogger:
    HEADER = [
        "received_at",
        "win_packet_index",
        "win_t_sec",
        "trace_frame",
        "win_x_mm",
        "win_y_mm",
        "win_z_mm",
        "win_roll_deg",
        "win_valid",
        "win_grip_open",
        "win_grip_close",
        "win_age_ms",
        "rtos_state_rx_perf_ns",
        "win_pose_rx_perf_ns",
        "win_pose_to_rtos_ms",
        "windows_echo_tx_perf_ns",
        "rtos_cmd_tx_perf_ns",
        "controller_exec_ms",
        "Fx_N",
        "Fy_N",
        "Fz_N",
        "wire_Fx_N",
        "wire_Fy_N",
        "wire_Fz_N",
        "corrected_Fx_N",
        "corrected_Fy_N",
        "corrected_Fz_N",
        "Tz_Nm",
        "target_x_m",
        "target_y_m",
        "target_z_m",
        "target_yaw_deg",
        "cmd_x_m",
        "cmd_y_m",
        "cmd_z_m",
        "cmd_sent",
    ]

    def __init__(self, log_dir=None):
        self.path = None
        self._file = None
        self._writer = None
        if log_dir is not None:
            resolved_log_dir = Path(log_dir)
            resolved_log_dir.mkdir(parents=True, exist_ok=True)
            timestamp = datetime.now().strftime("%y%m%d-%H%M%S")
            self.path = resolved_log_dir / f"admittance-{timestamp}.csv"
            self._file = self.path.open("w", newline="", encoding="utf-8")
            self._writer = csv.writer(self._file)
            self._writer.writerow(self.HEADER)

    def write(self, row):
        if self._writer is not None:
            self._writer.writerow(row)

    def close(self):
        if self._file is None:
            return
        try:
            self._file.flush()
            self._file.close()
        except Exception:
            pass


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Windows-driven Cartesian controller. Receives a pose stream "
            "(t,x,y,z,roll,valid[,GripOpen,GripClose[,speed,current,grasp_step_mm,contact_threshold]]) from Windows over UDP, adds the x/y/z/yaw "
            "offsets to the nominal Cartesian target (with a Windows->FANUC "
            "axis remap), packs the result into a 30-element command via "
            "FANUCController.fanucXYZYawConverter, and sends it to the RTOS "
            "whenever Windows asserts valid==1. RTOS state packets are still "
            "consumed for cycle pacing and F/T diagnostics, but their values "
            "are no longer fed back into the target computation."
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
    parser.add_argument("--lock-gripper-yaw", action="store_true",
                        help="ignore Windows roll input and keep gripper yaw fixed")
    parser.add_argument("--locked-yaw", type=float, default=0.0,
                        help="fixed gripper yaw in degrees when --lock-gripper-yaw is set")
    parser.add_argument("--float-yaw", action="store_true",
                        help=("force-guided rotation: rz is driven by contact torque "
                              "instead of the pen. Pure damper, no spring -- torque "
                              "gives angular rate, zero torque holds the current "
                              "angle rather than springing back. rz only; floating "
                              "rx/ry would let gravity tip the gripper over"))
    parser.add_argument("--float-yaw-damping", type=float, default=0.2,
                        metavar="NM_PER_DEG_S",
                        help=("float-yaw damping in N*m per (deg/s); rate = T/D. "
                              "Default 0.2, i.e. 1 N*m turns at 5 deg/s. Larger is "
                              "slower and steadier"))
    parser.add_argument("--float-yaw-deadband", type=float, default=0.15,
                        metavar="NM",
                        help=("torque magnitude in N*m below which rate is zero. A "
                              "pure damper has no spring to recentre it, so sensor "
                              "noise would otherwise integrate into a slow creep. "
                              "Applied softly (the threshold is subtracted) so there "
                              "is no jump at the boundary"))
    parser.add_argument("--float-yaw-rate-max", type=float, default=30.0,
                        metavar="DEG_S",
                        help="cap on float-yaw angular rate in deg/s (default 30)")
    parser.add_argument("--float-yaw-span", type=float, default=90.0,
                        metavar="DEG",
                        help=("travel limit: float yaw is clamped to +/- this many "
                              "degrees from the angle captured at the pedal press "
                              "(default 90)"))
    parser.add_argument("--float-yaw-sign", type=float, default=-1.0,
                        choices=(-1.0, 1.0), metavar="{-1,1}",
                        help=("direction of rotation per unit torque. Determined "
                              "empirically, not derived: two independent sign "
                              "conventions feed this -- whether the F/T sensor "
                              "reports applied or reaction torque, and the RTOS "
                              "euler convention R = Rx(-e2) Ry(-e1) Rz(-e0), which "
                              "already flips yaw once. +1 was tried first and the "
                              "gripper turned INTO the push, i.e. positive "
                              "feedback, so the default is -1. Flip it if the "
                              "sensor or the euler convention ever changes"))
    orient_group = parser.add_mutually_exclusive_group()
    orient_group.add_argument("--orient-euler", type=float, nargs=3, default=None,
                        metavar=("E0", "E1", "E2"),
                        help=(
                            "hold the gripper at a CONSTANT orientation, ignoring teleop "
                            "yaw entirely. Give the RTOS command Euler triple [e0 e1 e2] in "
                            "DEGREES. Convention (pinned in commit 76c829c, residual <0.11 deg): "
                            "R = Rx(-e2) Ry(-e1) Rz(-e0); baseline '0 0 180' = straight down. "
                            "Example: '0 45 180' points the gripper toward -x/-z at 45 deg "
                            "(use '0 -45 180' for +x/-z). Both the facing direction AND the "
                            "spin about the tool axis are frozen."
                        ))
    orient_group.add_argument("--orient-tilt", type=float, nargs=2, default=None,
                        metavar=("E1", "E2"),
                        help=(
                            "FULLY LOCK the gripper orientation in the robot base frame using "
                            "just the tilt e1 and baseline e2 (DEGREES); the spin e0 is fixed "
                            "to 0. Teleop yaw/roll cannot change the gripper attitude at all. "
                            "2-arg convenience form of --orient-euler 0 e1 e2. "
                            "Example: '45 180' locks the gripper pointing toward -x/-z at 45 "
                            "deg in the base frame. Mutually exclusive with --orient-euler."
                        ))
    orient_group.add_argument("--orient-aim", type=float, nargs=2, default=None,
                        metavar=("YAW", "TILT"),
                        help=(
                            "FULLY LOCK the gripper orientation by intuitive, DECOUPLED angles "
                            "(DEGREES): YAW = azimuth about the vertical base Z axis, TILT = "
                            "angle away from straight-down. YAW=0 aims toward -x; +YAW sweeps "
                            "-x -> -y -> +x. TILT=0 is straight down, 90 is horizontal. Unlike "
                            "--orient-euler's e0, YAW here actually rotates the facing direction "
                            "(it does not just spin the tool axis), so yaw and tilt do not "
                            "interfere. NOTE: near-vertical, YAW and a tool-axis spin coincide "
                            "(pole singularity); use --orient-tiltxy for three independent knobs. "
                            "Example: '0 45' aims -x/-z at 45 deg; '90 45' aims "
                            "-y/-z at 45 deg. Mutually exclusive with --orient-euler/--orient-tilt."
                        ))
    orient_group.add_argument("--orient-tiltxy", type=float, nargs="+", default=None,
                        metavar="ANGLE",
                        help=(
                            "FULLY LOCK the gripper orientation with THREE genuinely INDEPENDENT "
                            "knobs (DEGREES): 'TILTX TILTY [SPIN]'. TILTX = tilt about the base X "
                            "axis (leans toward +y), TILTY = tilt about the base Y axis (leans "
                            "toward -x), SPIN (optional, default 0) = rotation about the gripper's "
                            "own pointing/approach axis (rolls the gripper WITHOUT changing where "
                            "it aims). Unlike --orient-aim, these three do NOT collapse together "
                            "near vertical, so you can set lean-direction, lean-amount, and "
                            "gripper spin at the same time. Baseline '0 0 0' = straight down. "
                            "Example: '20 0 0' leans toward +y by 20 deg; '15 10 45' leans "
                            "tx=15/ty=10 and spins the gripper 45 deg. Mutually exclusive with "
                            "--orient-euler/--orient-tilt/--orient-aim."
                        ))
    parser.add_argument("--windows-bind-ip", default=WINDOWS_BIND_IP,
                        help="local IP to bind for the Windows pose stream")
    parser.add_argument("--windows-bind-port", type=int, default=WINDOWS_BIND_PORT,
                        help="local UDP port for the Windows pose stream")
    parser.add_argument("--windows-dest-ip", default=WINDOWS_DEST_IP,
                        help="Windows host that receives the EE pose echo")
    parser.add_argument("--windows-dest-port", type=int, default=WINDOWS_DEST_PORT,
                        help="UDP port on the Windows host for the pose echo")
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=None,
        help=(
            "opt-in directory for a per-cycle diagnostic CSV; disabled by "
            "default because these files grow very quickly"
        ),
    )
    parser.add_argument("--record-control-host", default=ROBOT_RECORD_HOST,
                        help="local UDP host for camera UI recording requests")
    parser.add_argument("--record-control-port", type=int, default=ROBOT_RECORD_PORT,
                        help="local UDP port for camera UI recording requests")
    parser.add_argument("--return-anchor-duration", type=float, default=2.0,
                        help="default seconds for smooth return-to-anchor motion")
    parser.add_argument("--wire-force-compensation-json", type=Path, default=None,
                        help=(
                            "optional wire_force_yaw_compensation.json from "
                            "scripts/calibrate_wire_force_vs_yaw.py. When set, "
                            "Fx/Fy/Fz echoed to Windows are corrected by "
                            "subtracting the yaw-dependent wire force. Raw force "
                            "is still used for robot control and logging."
                        ))
    parser.add_argument("--plot-force-vector", action="store_true",
                        help="open a live 3D plot of the force vector")
    parser.add_argument("--force-plot-source", choices=("corrected", "raw", "wire"),
                        default="corrected",
                        help="which force vector to plot when --plot-force-vector is enabled")
    parser.add_argument("--force-plot-limit-n", type=float, default=30.0,
                        help="symmetric +/- axis limit in Newtons for the 3D force plot")
    parser.add_argument("--force-plot-hz", type=float, default=15.0,
                        help="force plot refresh rate")
    parser.add_argument("--disable-gripper-rx-trigger", action="store_true",
                        help="disable gripper open/close actions from Windows GripOpen/GripClose UDP flags")
    parser.add_argument(
        "--gripper-close-position",
        type=float,
        default=GRIPPER_DEFAULT_CLOSE_POSITION_MM,
        metavar="MM",
        help=(
            "gripper internal position target used for Windows close triggers "
            f"(0..130; default {GRIPPER_DEFAULT_CLOSE_POSITION_MM:g}). Higher values "
            "leave the gripper more open; this is not the literal fingertip gap"
        ),
    )
    parser.add_argument("--force-world", action="store_true",
                        help=(
                            "rotate the F/T echoed to Windows from the gripper-mounted "
                            "sensor frame into a fixed world frame, so haptic feedback "
                            "direction stays correct when the gripper is tilted "
                            "(--orient-aim/--orient-tilt/--orient-euler). Uses the "
                            "straight-down pose as the reference: at straight-down the "
                            "output is unchanged, and any extra gripper rotation is undone "
                            "(F_out = R_home^-1 @ R_cur @ F_sensor). The CSV log and robot "
                            "control still use the raw sensor-frame force."
                        ))
    parser.add_argument("--force-world-test", default=None, metavar="FX,FY,FZ",
                        help=(
                            "DIAGNOSTIC: instead of the real force, echo a CONSTANT vector "
                            "(N) to Windows so the haptic axis/sign agreement can be checked "
                            "without contact. The vector is sent verbatim (no rotation). To "
                            "keep Windows' press-time bias F0=0, zero is sent for the first "
                            "--force-world-test-delay seconds after each pedal press, then the "
                            "constant. Requires --force-world. Example: --force-world-test 2,0,0"
                        ))
    parser.add_argument("--force-world-test-delay", type=float, default=1.0,
                        help="seconds of zero force after each pedal press before the "
                             "--force-world-test vector is injected (default 1.0)")
    parser.add_argument("--force-stop-limit", type=float, default=50.0,
                        help=(
                            "software force cap in N: when the raw force magnitude "
                            "|F| exceeds this, the robot latches and HOLDS its "
                            "current position (stops pushing) so the ~75N hardware "
                            "e-stop is never tripped. The latch clears on the next "
                            "anchor return (recovery). Set 0 to disable."
                        ))
    args = parser.parse_args()
    if not GRIPPER_MIN_POSITION_MM <= args.gripper_close_position <= GRIPPER_MAX_POSITION_MM:
        parser.error("--gripper-close-position must be within 0..130")
    if args.orient_tiltxy is not None and len(args.orient_tiltxy) not in (2, 3):
        parser.error(
            "--orient-tiltxy takes 2 or 3 values: TILTX TILTY [SPIN] (got "
            f"{len(args.orient_tiltxy)})"
        )
    if args.force_world_test is not None:
        try:
            parts = [float(v) for v in args.force_world_test.split(",")]
        except ValueError:
            parts = []
        if len(parts) != 3:
            parser.error("--force-world-test needs three comma-separated numbers, e.g. 2,0,0")
        args.force_world_test = tuple(parts)
        if not args.force_world:
            parser.error("--force-world-test requires --force-world")
    if args.float_yaw and args.lock_gripper_yaw:
        # Both claim rz. The yaw branch checks lock first, so this combination
        # would silently ignore --float-yaw -- and --lock-gripper-yaw can arrive
        # from LOCK_GRIPPER_YAW=1 in run-robot-controller.sh without being typed,
        # which makes the silence especially expensive to debug.
        parser.error("--float-yaw and --lock-gripper-yaw both control rz; pick one")
    if args.float_yaw and args.float_yaw_damping <= 0.0:
        parser.error("--float-yaw-damping must be > 0 (it is the divisor in rate = T/D)")
    return args


def parse_record_command(message):
    parts = [part.strip() for part in message.strip().split("|")]
    if not parts or not parts[0]:
        raise ValueError("empty record command")
    return parts[0].upper(), parts[1:]


def handle_record_command(robot_logger, anchor_state, controller, message, default_return_duration_s):
    command, args = parse_record_command(message)
    if command == "REQUEST_START":
        if len(args) != 5:
            raise ValueError(
                "REQUEST_START expects "
                "request_id|episode_id|episode_dir|t_request_wall_ns|t_request_perf_ns"
            )
        request_id, episode_id, episode_dir, request_wall_ns, request_perf_ns = args
        start_wall_ns, start_perf_ns = robot_logger.start(
            episode_id=episode_id,
            episode_dir=episode_dir,
            request_id=request_id,
            request_wall_ns=int(request_wall_ns),
            request_perf_ns=int(request_perf_ns),
        )
        return (
            f"START_CONFIRMED|{request_id}|{episode_id}|{episode_dir}|"
            f"{start_wall_ns}|{start_perf_ns}"
        )

    if command == "REQUEST_STOP":
        if len(args) != 4:
            raise ValueError(
                "REQUEST_STOP expects "
                "request_id|episode_id|t_request_wall_ns|t_request_perf_ns"
            )
        request_id, episode_id, request_wall_ns, request_perf_ns = args
        active_episode_id, stop_wall_ns, stop_perf_ns = robot_logger.stop(
            request_id=request_id,
            request_wall_ns=int(request_wall_ns),
            request_perf_ns=int(request_perf_ns),
        )
        if episode_id and episode_id != active_episode_id:
            raise ValueError(
                f"stop episode mismatch: requested {episode_id}, active {active_episode_id}"
            )
        return f"STOP_CONFIRMED|{request_id}|{active_episode_id}|{stop_wall_ns}|{stop_perf_ns}"

    if command == "REQUEST_DISCARD":
        if len(args) != 4:
            raise ValueError(
                "REQUEST_DISCARD expects "
                "request_id|episode_id|t_request_wall_ns|t_request_perf_ns"
            )
        request_id, episode_id, request_wall_ns, request_perf_ns = args
        active_episode_id, stop_wall_ns, stop_perf_ns = robot_logger.stop(
            request_id=request_id,
            request_wall_ns=int(request_wall_ns),
            request_perf_ns=int(request_perf_ns),
            status="discarded",
        )
        if episode_id and episode_id != active_episode_id:
            raise ValueError(
                f"discard episode mismatch: requested {episode_id}, active {active_episode_id}"
            )
        return (
            f"DISCARD_CONFIRMED|{request_id}|{active_episode_id}|"
            f"{stop_wall_ns}|{stop_perf_ns}"
        )

    if command == "PING":
        state = "recording" if robot_logger.recording else "ready"
        episode = robot_logger.episode_id if robot_logger.recording else ""
        anchor = "set" if anchor_state.anchor_pose is not None else "unset"
        returning = "returning" if anchor_state.returning else "not_returning"
        return f"PONG|{state}|{episode}|anchor={anchor}|{returning}"

    if command == "REQUEST_SET_ANCHOR":
        if len(args) != 3:
            raise ValueError(
                "REQUEST_SET_ANCHOR expects request_id|t_request_wall_ns|t_request_perf_ns"
            )
        if robot_logger.recording:
            raise RuntimeError("cannot set anchor while recording")
        request_id = args[0]
        anchor_x, anchor_y, anchor_z, anchor_yaw = anchor_state.set_anchor()
        print(
            f"[anchor] set anchor=({anchor_x:.4f}, {anchor_y:.4f}, "
            f"{anchor_z:.4f}) m yaw={anchor_yaw:.2f} deg"
        )
        return (
            f"ANCHOR_CONFIRMED|{request_id}|"
            f"{anchor_x}|{anchor_y}|{anchor_z}|{anchor_yaw}"
        )

    if command == "REQUEST_LOAD_ANCHOR":
        if len(args) != 7:
            raise ValueError(
                "REQUEST_LOAD_ANCHOR expects "
                "request_id|x_m|y_m|z_m|yaw_deg|t_request_wall_ns|t_request_perf_ns"
            )
        if robot_logger.recording:
            raise RuntimeError("cannot load anchor while recording")
        request_id, x_m, y_m, z_m, yaw_deg, _request_wall_ns, _request_perf_ns = args
        anchor_x, anchor_y, anchor_z, anchor_yaw = anchor_state.load_anchor(
            float(x_m),
            float(y_m),
            float(z_m),
            float(yaw_deg),
        )
        print(
            f"[anchor] loaded anchor=({anchor_x:.4f}, {anchor_y:.4f}, "
            f"{anchor_z:.4f}) m yaw={anchor_yaw:.2f} deg"
        )
        return (
            f"ANCHOR_LOADED|{request_id}|"
            f"{anchor_x}|{anchor_y}|{anchor_z}|{anchor_yaw}"
        )

    if command == "REQUEST_RETURN_ANCHOR":
        if len(args) not in (3, 4):
            raise ValueError(
                "REQUEST_RETURN_ANCHOR expects "
                "request_id|t_request_wall_ns|t_request_perf_ns[|duration_s]"
            )
        if robot_logger.recording:
            raise RuntimeError("cannot return to anchor while recording")
        request_id = args[0]
        duration_s = float(args[3]) if len(args) == 4 else float(default_return_duration_s)
        anchor_x, anchor_y, anchor_z, anchor_yaw = anchor_state.start_return(duration_s)
        controller.resetBackDriveLock()
        print(
            f"[anchor] returning to anchor=({anchor_x:.4f}, {anchor_y:.4f}, "
            f"{anchor_z:.4f}) m yaw={anchor_yaw:.2f} deg over {duration_s:.2f}s"
        )
        return f"RETURN_CONFIRMED|{request_id}|{duration_s}"

    if command == "REQUEST_CANCEL_RETURN":
        if len(args) != 3:
            raise ValueError(
                "REQUEST_CANCEL_RETURN expects request_id|t_request_wall_ns|t_request_perf_ns"
            )
        request_id = args[0]
        was_returning = anchor_state.cancel_return()
        print("[anchor] return cancelled" if was_returning else "[anchor] no return to cancel")
        return f"CANCEL_RETURN_CONFIRMED|{request_id}|{1 if was_returning else 0}"

    raise ValueError(f"unknown record command {command!r}")


def service_record_control(record_sock, robot_logger, anchor_state, controller, default_return_duration_s):
    while True:
        try:
            data, addr = record_sock.recvfrom(4096)
        except BlockingIOError:
            return

        message = data.decode("utf-8", errors="replace").strip()
        try:
            reply = handle_record_command(
                robot_logger,
                anchor_state,
                controller,
                message,
                default_return_duration_s,
            )
            print(f"[record-control] {addr[0]}:{addr[1]} {message!r} -> {reply}")
        except Exception as error:
            reply = f"ERR|{error}"
            print(f"[record-control] {addr[0]}:{addr[1]} {message!r} -> {reply}")
        record_sock.sendto(reply.encode("utf-8"), addr)


def start_admittance_controller(config):
    free_udp_port(LOCAL_RECV_PORT, label="RTOS state recv")
    free_udp_port(LOCAL_SEND_PORT, label="RTOS cmd send")
    free_udp_port(config.windows_bind_port, label="windows pose")

    controller = FANUCController()
    wire_compensator = None
    if config.wire_force_compensation_json is not None:
        wire_compensator = WireForceCompensator.from_json(config.wire_force_compensation_json)

    recv_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    send_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    windows_send_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    record_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    windows_listener = WindowsPoseListener(
        config.windows_bind_ip, config.windows_bind_port
    )
    csv_logger = ControlCsvLogger(config.log_dir)
    robot_logger = RobotEpisodeLogger()
    anchor_state = AnchorReturnState(
        latest_yaw_deg=config.locked_yaw if config.lock_gripper_yaw else config.yaw
    )
    gripper_rx_trigger_enabled = not config.disable_gripper_rx_trigger
    gripper_executor = GripperTriggerExecutor(gripper_rx_trigger_enabled)
    force_plotter = None
    if config.plot_force_vector:
        force_plotter = ForceVectorPlotter(
            source=config.force_plot_source,
            limit_n=config.force_plot_limit_n,
            update_hz=config.force_plot_hz,
        )

    try:
        recv_sock.bind((LOCAL_IP, LOCAL_RECV_PORT))
        recv_sock.settimeout(RTOS_RECV_TIMEOUT_SECONDS)
        send_sock.bind((LOCAL_IP, LOCAL_SEND_PORT))
        record_sock.bind((config.record_control_host, config.record_control_port))
        record_sock.setblocking(False)
        windows_listener.start()
        if force_plotter is not None:
            force_plotter.start()

        print(f"Listening for RTOS state on {LOCAL_IP}:{LOCAL_RECV_PORT}")
        print(
            f"Sending joint commands from {LOCAL_IP}:{LOCAL_SEND_PORT} "
            f"to {SERVER_IP}:{SERVER_RECV_PORT}"
        )
        print(
            f"Listening for Windows pose stream on "
            f"{config.windows_bind_ip}:{config.windows_bind_port} "
            f"(payload: t_sec,x_mm,y_mm,z_mm,roll_deg,valid[,GripOpen,GripClose[,speed,current,grasp_step_mm,contact_threshold]]; "
            f"command sent only when valid==1)"
        )
        print(
            f"Echoing EE pose + F/T to Windows at "
            f"{config.windows_dest_ip}:{config.windows_dest_port} "
            f"(payload: t_sec,x_mm,y_mm,z_mm,roll_deg,valid,"
            f"Fx,Fy,Fz,Tx,Ty,Tz)"
        )
        print(
            f"CLI nominal (display fallback only until first valid=1): "
            f"Gx={config.gx:.4f} m, Gy={config.gy:.4f} m, "
            f"Gz={config.gz:.4f} m, Yaw={config.yaw:.3f} deg"
        )
        if config.lock_gripper_yaw:
            print(f"Gripper yaw lock enabled: yaw={config.locked_yaw:.3f} deg")
        if config.orient_euler is not None:
            print(
                "Fixed gripper orientation enabled (teleop yaw ignored): "
                f"command Euler [{config.orient_euler[0]:.2f}, "
                f"{config.orient_euler[1]:.2f}, {config.orient_euler[2]:.2f}] deg"
            )
        if config.orient_tilt is not None:
            print(
                "Gripper orientation fully locked (base frame, teleop cannot change it): "
                f"e0=0.00, e1={config.orient_tilt[0]:.2f} deg, e2={config.orient_tilt[1]:.2f} deg"
            )
        if config.orient_aim is not None:
            e0r, e1r, e2r = fanuc_euler_from_aim(
                math.radians(config.orient_aim[0]), math.radians(config.orient_aim[1])
            )
            print(
                "Gripper orientation fully locked by aim (base frame, teleop cannot change it): "
                f"yaw={config.orient_aim[0]:.2f} deg (azimuth about vertical), "
                f"tilt={config.orient_aim[1]:.2f} deg (from down) "
                f"-> Euler [{math.degrees(e0r):.2f}, {math.degrees(e1r):.2f}, "
                f"{math.degrees(e2r):.2f}] deg"
            )
        if config.orient_tiltxy is not None:
            txy_spin_deg = config.orient_tiltxy[2] if len(config.orient_tiltxy) > 2 else 0.0
            e0r, e1r, e2r = fanuc_euler_from_tiltxy(
                math.radians(config.orient_tiltxy[0]),
                math.radians(config.orient_tiltxy[1]),
                math.radians(txy_spin_deg),
            )
            print(
                "Gripper orientation fully locked by tiltxy (base frame, teleop cannot change it): "
                f"tiltx={config.orient_tiltxy[0]:.2f} deg (about base X), "
                f"tilty={config.orient_tiltxy[1]:.2f} deg (about base Y), "
                f"spin={txy_spin_deg:.2f} deg (about approach axis) "
                f"-> Euler [{math.degrees(e0r):.2f}, {math.degrees(e1r):.2f}, "
                f"{math.degrees(e2r):.2f}] deg"
            )
        if config.force_world:
            print(
                "World-frame force echo enabled: F/T sent to Windows is rotated "
                "S = R_home^-1 @ R_cur @ F, removing the FULL gripper orientation "
                "(yaw AND tilt); orientation-independent. Raw force still used "
                "for control/logging."
            )
            print(
                "  >> TURN WINDOWS BASE-COMP (B) OFF while using --force-world. "
                "This mode already removes yaw+tilt, so it owns the rotation. "
                "Windows base-comp only removes yaw (rotateZDeg(F,-yaw)) and never "
                "tilt -- leaving it ON both double-applies yaw AND leaves tilt. "
                "base-comp OFF = fixed device remap only, and both come out right."
            )
        print(
            "Base will be captured from the robot's current pose on the "
            "first valid=1 packet; thereafter target = base + Windows delta."
        )
        if gripper_rx_trigger_enabled:
            print("Windows GripOpen/GripClose trigger mode enabled")
        else:
            print("Windows GripOpen/GripClose trigger mode disabled")
        if csv_logger.path is not None:
            print(f"Logging diagnostic CSV to {csv_logger.path}")
        else:
            print("Per-cycle diagnostic CSV logging is disabled")
        if wire_compensator is not None:
            print(
                "Wire force compensation enabled for Windows haptics: "
                f"{Path(config.wire_force_compensation_json).expanduser().resolve()}"
            )
        if force_plotter is not None:
            print(
                "Force vector plot enabled: "
                f"source={config.force_plot_source}, "
                f"limit=+/-{config.force_plot_limit_n:.1f} N, "
                f"hz={config.force_plot_hz:.1f}"
            )
        print(
            f"Recording control requests: listening on "
            f"{config.record_control_host}:{config.record_control_port}"
        )
        print(
            "Anchor controls via camera UI: "
            "a=set current pose, r=return to anchor, c=cancel return"
        )
        print("Press Ctrl+C to stop.\n")

        last_print_time = time.time()
        start_time = last_print_time
        cycle_count = 0
        exec_time_sum_s = 0.0
        cmd_sent_count = 0
        windows_echo_sent_count = 0
        # Software force-limit latch: set when |F| exceeds --force-stop-limit,
        # holds the robot in place until the next anchor return clears it.
        force_stopped = False

        # On every valid 0->1 edge ("pedal pressed"), the controller
        # recaptures both the robot's current Cartesian pose and the Windows
        # pose at that instant. From then on, the target is computed as
        # base_robot + (current_window - base_window), so no jump occurs at
        # the press and the Windows delta restarts from zero. Releasing
        # (valid=0) freezes the robot at its last commanded pose; the next
        # press resumes from there rather than snapping back to the initial
        # capture, so the user can repeatedly tap the pedal without the
        # robot jumping back to the first position.
        base_robot = None    # (gx_m, gy_m, gz_m, yaw_deg) in FANUC frame
        base_window = None   # (x_mm, y_mm, z_mm, roll_deg) in raw Windows frame
        prev_valid = 0
        pedal_press_time = None  # perf time of the last valid 0->1 edge (force-world-test)
        # RTOS yaw is not currently trusted, so the controller tracks the
        # last commanded yaw in software and uses it as the new base_yaw on
        # the next pedal press.
        last_commanded_yaw = config.locked_yaw if config.lock_gripper_yaw else config.yaw
        # Float-yaw state. All degrees. Re-seeded on every pedal 0->1 edge.
        float_yaw_cmd = None        # integrated command angle
        float_yaw_base = None       # angle at the press, centre of the travel limit
        float_yaw_tz0 = 0.0         # torque at the press, subtracted as bias
        float_yaw_prev_ns = None    # for dt; None skips one integration step
        float_yaw_span_warned = False

        # Precompute the constant orientation command (degrees -> radians) once.
        # Both --orient-euler and --orient-tilt FULLY LOCK the gripper
        # orientation in the robot base frame; teleop yaw/roll no longer affect
        # the gripper attitude at all. --orient-tilt is the 2-arg convenience
        # form that fixes the spin component e0 to 0 (only e1/e2 given). None ->
        # default behavior ([GYaw, 0, pi]: gripper down, yaw tracks teleop).
        if config.orient_euler is not None:
            fixed_euler_rad = tuple(math.radians(a) for a in config.orient_euler)
        elif config.orient_tilt is not None:
            e1_deg, e2_deg = config.orient_tilt
            fixed_euler_rad = (0.0, math.radians(e1_deg), math.radians(e2_deg))
        elif config.orient_aim is not None:
            yaw_deg, tilt_deg = config.orient_aim
            fixed_euler_rad = fanuc_euler_from_aim(
                math.radians(yaw_deg), math.radians(tilt_deg)
            )
        elif config.orient_tiltxy is not None:
            tiltx_deg, tilty_deg = config.orient_tiltxy[0], config.orient_tiltxy[1]
            spin_deg = config.orient_tiltxy[2] if len(config.orient_tiltxy) > 2 else 0.0
            fixed_euler_rad = fanuc_euler_from_tiltxy(
                math.radians(tiltx_deg), math.radians(tilty_deg), math.radians(spin_deg)
            )
        else:
            fixed_euler_rad = None

        # World-frame force echo. The corrected F/T arrives in the GRIPPER/tool
        # frame. We remove the FULL gripper orientation (yaw AND tilt) so the
        # echoed force is orientation-independent: S = R_home^-1 @ R_cur @ F,
        # where R_home = R([0,0,pi]) (straight-down). The R_home^-1 = Rx(pi)
        # factor is the fixed sign convention the Windows device expects (it
        # flips Y/Z); dropping it makes those axes feel reversed. Windows only
        # ever removed yaw (rotateZDeg(F,-yaw)) and never tilt, so use this with
        # base-comp OFF -- FANUC now owns the whole rotation.
        force_world_ref_inv = (
            _transpose3(rotation_from_fanuc_euler(0.0, 0.0, math.pi))
            if config.force_world else None
        )
        # ACTUAL gripper orientation for --orient-aim, for force rotation only.
        # The robot does NOT swing the tilt azimuth with yaw the way the aim
        # euler implies; empirically the gripper leans a FIXED direction (tilt
        # about base Y, toward -X) and yaw just SPINS it about its approach axis
        # (verified: --orient-aim 0 30 and -80 30 and 80 30 all lean -X). So the
        # real pose is R = Ry(tilt) @ Rx(pi) @ Rz(-yaw). rotation_from_fanuc_euler
        # of the aim euler would give the wrong (yaw-swung) azimuth, making the
        # force feedback wrong ONLY when yaw AND tilt are both nonzero. This is
        # static (locked), so precompute it once; used in place of R_cur below.
        force_world_R_cur_override = None
        if config.force_world and config.orient_aim is not None:
            _aim_yaw_rad = math.radians(config.orient_aim[0])
            _aim_tilt_rad = math.radians(config.orient_aim[1])
            force_world_R_cur_override = _matmul3(
                _matmul3(_rot_y(_aim_tilt_rad), _rot_x(math.pi)),
                _rot_z(-_aim_yaw_rad),
            )

        while True:
            service_record_control(
                record_sock,
                robot_logger,
                anchor_state,
                controller,
                config.return_anchor_duration,
            )
            service_gripper_triggers(
                windows_listener,
                gripper_executor,
                gripper_rx_trigger_enabled,
                config.gripper_close_position,
            )

            try:
                data, addr = recv_sock.recvfrom(1024)
            except socket.timeout:
                service_record_control(
                    record_sock,
                    robot_logger,
                    anchor_state,
                    controller,
                    config.return_anchor_duration,
                )
                service_gripper_triggers(
                    windows_listener,
                    gripper_executor,
                    gripper_rx_trigger_enabled,
                    config.gripper_close_position,
                )
                # No RTOS state arrived this tick: skip impedance/IK/send/CSV
                # entirely, but still emit a zero-filled echo to Windows so
                # the downstream listener keeps seeing packets, and surface
                # Windows-pose updates so the user can see incoming values
                # in real time.
                zero_payload = (
                    "0.000000,0.000,0.000,0.000,0.000000,0,"
                    "0.000000,0.000000,0.000000,"
                    "0.000000,0.000000,0.000000\n"
                )
                try:
                    windows_send_sock.sendto(
                        zero_payload.encode("utf-8"),
                        (config.windows_dest_ip, config.windows_dest_port),
                    )
                    windows_echo_sent_count += 1
                except OSError as error:
                    if windows_echo_sent_count == 0:
                        print(f"[windows-echo] sendto failed: {error}")

                now = time.time()
                if now - last_print_time >= PRINT_INTERVAL_SECONDS:
                    pose = windows_listener.get()
                    udp_raw = pose.last_raw if pose.last_raw else "(none)"
                    if pose.received_count == 0:
                        print(
                            f"[no-rtos] no valid Windows packet yet "
                            f"(rx={pose.received_count}, "
                            f"rejected={pose.rejected_count}, "
                            f"last_fields={pose.last_field_count}, "
                            f"raw=\"{udp_raw}\")"
                        )
                    else:
                        print(
                            f"[no-rtos] x={pose.x_mm:8.2f} mm, "
                            f"y={pose.y_mm:8.2f} mm, z={pose.z_mm:8.2f} mm, "
                            f"yaw={pose.roll_deg:7.2f} deg | "
                            f"valid={pose.valid} open={pose.grip_open} close={pose.grip_close} "
                            f"(cum 1s={pose.valid_one_count}, "
                            f"0s={pose.valid_zero_count}) | "
                            f"rx={pose.received_count}, "
                            f"rejected={pose.rejected_count} | "
                            f"raw=\"{udp_raw}\" "
                            f"(skipping computation)"
                        )
                    cycle_count = 0
                    exec_time_sum_s = 0.0
                    cmd_sent_count = 0
                    windows_echo_sent_count = 0
                    last_print_time = now
                continue

            sender_ip, sender_port = addr

            if sender_ip != SERVER_IP or sender_port != SERVER_SEND_PORT:
                continue
            if len(data) != RECEIVED_BYTES:
                continue

            # All trace timestamps below share Ubuntu's perf_counter_ns clock.
            # The RTOS packet arrival is the fixed 100 Hz cycle reference.
            rtos_state_rx_perf_ns = time.perf_counter_ns()
            cycle_t0 = time.perf_counter()

            unpacked = struct.unpack(RECEIVED_FORMAT, data)
            # RTOS reports the current EE position (m) in the first three
            # slots. The yaw slot in the RTOS frame is not yet confirmed,
            # so the controller does not extract yaw from there -- the
            # base yaw uses `config.yaw` instead and tracks the Windows
            # roll delta from there.
            curr_x_m = unpacked[0]
            curr_y_m = unpacked[1]
            curr_z_m = unpacked[2]
            anchor_state.update_latest(curr_x_m, curr_y_m, curr_z_m, last_commanded_yaw)
            # EE linear velocity (m/s) -- 13th, 14th, 15th doubles in the
            # packet -- feeds the velocity-damping term in the converter.
            Vx, Vy, Vz = unpacked[12], unpacked[13], unpacked[14]
            # F/T block lives in [18:24] (Fx, Fy, Fz, Tx, Ty, Tz).
            Fx, Fy, Fz = unpacked[18], unpacked[19], unpacked[20]
            Tx, Ty, Tz = unpacked[21], unpacked[22], unpacked[23]

            # Software force limit: latch a hold when |F| crosses the cap, before
            # the ~75N hardware e-stop can trip. Cleared on anchor return below.
            force_mag = math.sqrt(Fx * Fx + Fy * Fy + Fz * Fz)
            if (config.force_stop_limit > 0 and not force_stopped
                    and force_mag > config.force_stop_limit):
                force_stopped = True
                print(
                    f"[FORCE-STOP] |F|={force_mag:.1f} N > {config.force_stop_limit:.0f} N "
                    f"-- holding position. Return to anchor to recover and mark FAIL."
                )

            pose = windows_listener.get()
            win_pose_to_rtos_ms = (
                (rtos_state_rx_perf_ns - pose.last_received_perf_ns) / 1_000_000.0
                if pose.received_count > 0 and pose.last_received_perf_ns > 0
                else float("nan")
            )

            if wire_compensator is None:
                wire_Fx, wire_Fy, wire_Fz = 0.0, 0.0, 0.0
                corrected_Fx, corrected_Fy, corrected_Fz = Fx, Fy, Fz
            else:
                (
                    corrected_Fx,
                    corrected_Fy,
                    corrected_Fz,
                    wire_Fx,
                    wire_Fy,
                    wire_Fz,
                ) = wire_compensator.corrected(last_commanded_yaw, Fx, Fy, Fz)

            if force_plotter is not None:
                if config.force_plot_source == "raw":
                    plot_Fx, plot_Fy, plot_Fz = Fx, Fy, Fz
                elif config.force_plot_source == "wire":
                    plot_Fx, plot_Fy, plot_Fz = wire_Fx, wire_Fy, wire_Fz
                else:
                    plot_Fx, plot_Fy, plot_Fz = corrected_Fx, corrected_Fy, corrected_Fz
                force_plotter.update(plot_Fx, plot_Fy, plot_Fz, last_commanded_yaw)

# Echo the current EE pose plus the corrected F/T block back to
            # Windows as one ASCII CSV line. Position is converted from
            # meters to millimeters; roll mirrors the last commanded yaw;
            # valid mirrors the Windows pedal flag. Fx/Fy/Fz are corrected
            # for yaw-dependent camera-wire force when a compensation table
            # is configured; Tx/Ty/Tz are forwarded verbatim.
            t_sec_echo = time.time() - start_time
            # Forces/torques sent to Windows. With --force-world they are
            # rotated tool->base (S = R_cur @ F) into the true FANUC base frame,
            # removing the FULL gripper orientation (yaw AND tilt). R_cur uses
            # the orientation actually commanded (constant when locked via
            # --orient-aim, else [yaw, 0, pi]).
            echo_Fx, echo_Fy, echo_Fz = corrected_Fx, corrected_Fy, corrected_Fz
            echo_Tx, echo_Ty, echo_Tz = Tx, Ty, Tz
            if force_world_ref_inv is not None:
                if force_world_R_cur_override is not None:
                    # --orient-aim: use the ACTUAL gripper pose (fixed -X lean +
                    # yaw spin), not the aim euler's yaw-swung azimuth.
                    R_cur = force_world_R_cur_override
                    cur_e0, cur_e1, cur_e2 = fixed_euler_rad
                else:
                    if fixed_euler_rad is not None:
                        cur_e0, cur_e1, cur_e2 = fixed_euler_rad
                    else:
                        cur_e0, cur_e1, cur_e2 = math.radians(last_commanded_yaw), 0.0, math.pi
                    R_cur = rotation_from_fanuc_euler(cur_e0, cur_e1, cur_e2)
                R_rel = _matmul3(force_world_ref_inv, R_cur)
                echo_Fx, echo_Fy, echo_Fz = _matvec3(
                    R_rel, [corrected_Fx, corrected_Fy, corrected_Fz]
                )
                echo_Tx, echo_Ty, echo_Tz = _matvec3(R_rel, [Tx, Ty, Tz])
            if config.force_world_test is not None:
                # Diagnostic: override the echoed force with a CONSTANT vector,
                # sent verbatim (no rotation). Hold zero for the first
                # force_world_test_delay s after each pedal press so Windows'
                # press-time bias F0 = 0, then inject the constant so the
                # operator feels a pure, known vector.
                test_live = (
                    pose.valid == 1
                    and pedal_press_time is not None
                    and (time.perf_counter() - pedal_press_time)
                    >= config.force_world_test_delay
                )
                echo_Fx, echo_Fy, echo_Fz = (
                    config.force_world_test if test_live else (0.0, 0.0, 0.0)
                )
                echo_Tx, echo_Ty, echo_Tz = 0.0, 0.0, 0.0
            # Yaw reported to Windows = the true gripper AZIMUTH about vertical
            # (last_commanded_yaw). Do NOT send the RTOS euler e0 here: for a
            # tilted gripper e0 mixes yaw and tilt (off the azimuth by several
            # deg), which corrupts Windows' yaw-based force compensation only
            # when tilted -- the exact "yaw ok, tilt wrong" regression.
            echo_yaw = last_commanded_yaw
            # This timestamp is carried to Windows with the source frame ID.
            # It is not compared against the Windows clock; it permits joining
            # the Windows trace with the Ubuntu per-cycle CSV.
            windows_echo_queued_perf_ns = time.perf_counter_ns()
            echo_payload = (
                f"{t_sec_echo:.6f},"
                f"{curr_x_m * 1000.0:.3f},"
                f"{curr_y_m * 1000.0:.3f},"
                f"{curr_z_m * 1000.0:.3f},"
                f"{echo_yaw:.6f},"
                f"{int(pose.valid)},"
                f"{echo_Fx:.6f},{echo_Fy:.6f},{echo_Fz:.6f},"
                f"{echo_Tx:.6f},{echo_Ty:.6f},{echo_Tz:.6f},"
                f"{pose.trace_frame},{pose.t_sec:.6f},"
                f"{rtos_state_rx_perf_ns},{pose.last_received_perf_ns},"
                f"{windows_echo_queued_perf_ns}\n"
            )
            windows_echo_tx_perf_ns = 0
            try:
                windows_send_sock.sendto(
                    echo_payload.encode("utf-8"),
                    (config.windows_dest_ip, config.windows_dest_port),
                )
                windows_echo_sent_count += 1
                windows_echo_tx_perf_ns = time.perf_counter_ns()
            except OSError as error:
                if windows_echo_sent_count == 0:
                    print(f"[windows-echo] sendto failed: {error}")

            # On every valid 0->1 edge, recapture the robot's current
            # Cartesian pose straight from the RTOS state and the Windows
            # pose at that instant. The yaw base uses the last commanded
            # yaw (RTOS yaw is not trusted). This keeps the robot at its
            # last commanded position when the pedal is pressed again --
            # only the relative Windows delta is reset.
            if pose.valid == 1 and prev_valid == 0:
                pedal_press_time = time.perf_counter()
                base_yaw = config.locked_yaw if config.lock_gripper_yaw else last_commanded_yaw
                base_robot = (curr_x_m, curr_y_m, curr_z_m, base_yaw)
                base_window = (pose.x_mm, pose.y_mm, pose.z_mm, pose.roll_deg)
                # Release any prior jumping-prevention lock so the operator
                # can resume from the new base on this pedal press.
                controller.resetBackDriveLock()
                # Re-seed float yaw from the same base. Capturing Tz here as a
                # bias is what keeps this bounded: a pure damper has no spring
                # to recentre it, so a standing torque offset -- sensor zero
                # drift, camera-wire pull at this pose -- would integrate into
                # unbounded rotation rather than settling anywhere.
                float_yaw_cmd = base_yaw
                float_yaw_base = base_yaw
                float_yaw_tz0 = Tz
                float_yaw_prev_ns = None
                float_yaw_span_warned = False
                if config.float_yaw:
                    print(f"[float-yaw] armed at {base_yaw:.2f} deg, "
                          f"Tz bias {float_yaw_tz0:+.3f} Nm, "
                          f"travel +/-{config.float_yaw_span:.0f} deg, "
                          f"sign {config.float_yaw_sign:+.0f}")
                print(
                    f"[pedal] valid 0->1 -- recapturing base: "
                    f"robot=({base_robot[0]:.4f}, {base_robot[1]:.4f}, "
                    f"{base_robot[2]:.4f}) m, yaw={base_robot[3]:.2f} deg | "
                    f"windows_ref=({base_window[0]:.2f}, "
                    f"{base_window[1]:.2f}, {base_window[2]:.2f}) mm, "
                    f"roll={base_window[3]:.2f} deg"
                )
            prev_valid = pose.valid

            # --- Float yaw ------------------------------------------------
            # Integrate contact torque into the rz command: rate = T/D, a pure
            # damper with no spring term. A steady torque gives a steady rate;
            # zero torque gives zero rate, so the gripper stops and holds where
            # it ended up instead of springing back to a commanded angle. That
            # is the "turns while pushed, stays put when released" behaviour.
            #
            # Only runs while the pedal is held, so releasing the pedal freezes
            # the angle. Tz is taken raw from the sensor: the gripper hangs down
            # along the tool axis, so sensor Z is roughly the vertical yaw axis.
            # Note nothing in this file rotates torques between frames the way
            # --force-world does for forces, so a strongly tilted gripper would
            # mix axes here.
            if (config.float_yaw and pose.valid == 1
                    and float_yaw_cmd is not None):
                dt_float = 0.0
                if float_yaw_prev_ns is not None:
                    dt_float = (rtos_state_rx_perf_ns - float_yaw_prev_ns) / 1e9
                    dt_float = min(max(dt_float, 0.0), 0.05)
                float_yaw_prev_ns = rtos_state_rx_perf_ns

                tz_rel = Tz - float_yaw_tz0
                if abs(tz_rel) <= config.float_yaw_deadband:
                    tz_rel = 0.0
                else:
                    # Soft deadband: shift rather than gate, so crossing the
                    # threshold does not step the rate.
                    tz_rel -= math.copysign(config.float_yaw_deadband, tz_rel)
                # Sign must make this NEGATIVE feedback: the gripper has to turn
                # the way it is being pushed, so that turning relieves the torque
                # and the rate decays to zero. Get it backwards and the rotation
                # drives further into the contact, raising the torque that caused
                # it -- a runaway bounded only by the rate and travel limits.
                tz_rel *= config.float_yaw_sign

                rate_deg_s = 0.0
                if config.float_yaw_damping > 0.0:
                    rate_deg_s = tz_rel / config.float_yaw_damping
                rate_deg_s = max(-config.float_yaw_rate_max,
                                 min(config.float_yaw_rate_max, rate_deg_s))

                float_yaw_cmd += rate_deg_s * dt_float
                span_lo = float_yaw_base - config.float_yaw_span
                span_hi = float_yaw_base + config.float_yaw_span
                if float_yaw_cmd < span_lo or float_yaw_cmd > span_hi:
                    float_yaw_cmd = min(max(float_yaw_cmd, span_lo), span_hi)
                    if not float_yaw_span_warned:
                        print(f"[float-yaw] travel limit reached at "
                              f"{float_yaw_cmd:.1f} deg "
                              f"(+/-{config.float_yaw_span:.0f} from "
                              f"{float_yaw_base:.1f}); check the Tz bias if this "
                              f"was not a real contact")
                        float_yaw_span_warned = True
            else:
                # Pedal up or float disabled: drop the dt reference so the next
                # press does not integrate across the gap.
                float_yaw_prev_ns = None

            # Compute the target Cartesian. Until the base has been
            # captured, fall back to the CLI nominal so the print/CSV is
            # still meaningful (cmd_sent is gated on valid==1, so nothing
            # is actually sent in that pre-capture window).
            if base_robot is not None:
                base_gx, base_gy, base_gz, base_yaw = base_robot
                base_wx, base_wy, base_wz, base_wroll = base_window

                # Windows deltas in the raw Windows frame (mm, deg).
                wdx_mm = pose.x_mm - base_wx
                wdy_mm = pose.y_mm - base_wy
                wdz_mm = pose.z_mm - base_wz
                wdroll_deg = pose.roll_deg - base_wroll

                # Axis remap Windows -> FANUC:
                #   Windows Z -> FANUC X
                #   Windows X -> FANUC Y
                #   Windows Y -> FANUC Z
                dx_m = wdz_mm / 1000.0
                dy_m = wdx_mm / 1000.0
                dz_m = wdy_mm / 1000.0

                gx = base_gx + dx_m
                gy = base_gy + dy_m
                gz = base_gz + dz_m
                if config.lock_gripper_yaw:
                    yaw = config.locked_yaw
                elif config.float_yaw:
                    # Pen roll is ignored entirely -- rz belongs to the torque
                    # integrator now. The operator loses nothing they could feel,
                    # since the Touch renders no torque either way.
                    yaw = float_yaw_cmd if float_yaw_cmd is not None else base_yaw
                else:
                    yaw = base_yaw + wdroll_deg
            else:
                gx = config.gx
                gy = config.gy
                gz = config.gz
                yaw = config.locked_yaw if config.lock_gripper_yaw else config.yaw

            return_target, return_done = anchor_state.target()
            anchor_return_active = return_target is not None
            if return_target is not None:
                gx, gy, gz, yaw = return_target
                if return_done:
                    base_robot = (gx, gy, gz, yaw)
                    base_window = (pose.x_mm, pose.y_mm, pose.z_mm, pose.roll_deg)
                    print("[anchor] return complete")

            # Force-stop handling: an anchor return is the recovery action and
            # clears the latch; otherwise, while latched, ignore teleop and hold
            # the current measured pose so the robot stops pushing into contact.
            if anchor_return_active:
                if force_stopped:
                    print("[FORCE-STOP] cleared by anchor return")
                force_stopped = False
            elif force_stopped:
                gx, gy, gz = curr_x_m, curr_y_m, curr_z_m
                yaw = last_commanded_yaw

            # fanucXYZYawConverter expects Yaw in radians, so convert from
            # the degree-based representation used everywhere else in this
            # script. The current EE position (curr_*_m) and force readings
            # (Fx/Fy/Fz) feed the jumping-prevented admittance algorithm
            # inside the converter; the position it sends to the RTOS may
            # therefore differ from the (gx, gy, gz) target reported here.
            yaw = clamp_gripper_yaw(yaw)
            target_cart = (gx, gy, gz, yaw)
            yaw_rad = math.radians(yaw)
            udp_cmd = controller.fanucXYZYawConverter(
                gx, gy, gz, yaw_rad,
                curr_x_m, curr_y_m, curr_z_m,
                Fx, Fy, Fz,
                Vx, Vy, Vz,
                fixed_euler=fixed_euler_rad,
            )

            # Normal tele-op commands are gated by the Windows pedal. Anchor
            # return is an explicit camera-UI command, so it must send even
            # when the pedal is released; otherwise the saved position/yaw
            # would not actually be restored.
            cmd_sent = pose.valid == 1 or anchor_return_active or force_stopped
            rtos_cmd_tx_perf_ns = 0
            if cmd_sent:
                packed = struct.pack(SEND_FORMAT, *udp_cmd)
                send_sock.sendto(packed, (SERVER_IP, SERVER_RECV_PORT))
                cmd_sent_count += 1
                last_commanded_yaw = yaw

                rtos_cmd_tx_perf_ns = time.perf_counter_ns()

            controller_exec_ms = (time.perf_counter() - cycle_t0) * 1000.0
            exec_time_sum_s += controller_exec_ms / 1000.0
            cycle_count += 1

            now = time.time()
            Gx_new, Gy_new, Gz_new, Yaw_new = target_cart
            age_ms = (
                (now - pose.last_received_at) * 1000.0
                if pose.received_count > 0 else float("nan")
            )
            csv_logger.write([
                datetime.now().isoformat(timespec="milliseconds"),
                pose.received_count,
                pose.t_sec,
                pose.trace_frame,
                pose.x_mm,
                pose.y_mm,
                pose.z_mm,
                pose.roll_deg,
                pose.valid,
                pose.grip_open,
                pose.grip_close,
                f"{age_ms:.1f}" if pose.received_count > 0 else "",
                rtos_state_rx_perf_ns,
                pose.last_received_perf_ns if pose.received_count > 0 else "",
                f"{win_pose_to_rtos_ms:.3f}" if pose.received_count > 0 else "",
                windows_echo_tx_perf_ns or "",
                rtos_cmd_tx_perf_ns or "",
                f"{controller_exec_ms:.3f}",
                Fx, Fy, Fz,
                wire_Fx, wire_Fy, wire_Fz,
                corrected_Fx, corrected_Fy, corrected_Fz,
                Tz,
                Gx_new, Gy_new, Gz_new, Yaw_new,
                udp_cmd[0], udp_cmd[1], udp_cmd[2],
                1 if cmd_sent else 0,
            ])
            robot_logger.write_control_cycle(
                win_packet_index=pose.received_count,
                win_t_sec=pose.t_sec,
                win_x_mm=pose.x_mm,
                win_y_mm=pose.y_mm,
                win_z_mm=pose.z_mm,
                win_roll_deg=pose.roll_deg,
                win_valid=pose.valid,
                win_grip_open=pose.grip_open,
                win_grip_close=pose.grip_close,
                win_age_ms=f"{age_ms:.1f}" if pose.received_count > 0 else "",
                curr_x_m=curr_x_m,
                curr_y_m=curr_y_m,
                curr_z_m=curr_z_m,
                Vx_m_s=Vx,
                Vy_m_s=Vy,
                Vz_m_s=Vz,
                Fx_N=Fx,
                Fy_N=Fy,
                Fz_N=Fz,
                Tx_Nm=Tx,
                Ty_Nm=Ty,
                Tz_Nm=Tz,
                target_x_m=Gx_new,
                target_y_m=Gy_new,
                target_z_m=Gz_new,
                target_yaw_deg=Yaw_new,
                cmd_sent=cmd_sent,
                wire_Fx_N=wire_Fx,
                wire_Fy_N=wire_Fy,
                wire_Fz_N=wire_Fz,
                corrected_Fx_N=corrected_Fx,
                corrected_Fy_N=corrected_Fy,
                corrected_Fz_N=corrected_Fz,
            )

            if now - last_print_time >= PRINT_INTERVAL_SECONDS:
                elapsed = now - last_print_time
                avg_exec_ms = (exec_time_sum_s / cycle_count) * 1000.0
                rate_hz = cycle_count / elapsed if elapsed > 0 else 0.0
                udp_raw = pose.last_raw if pose.last_raw else "(none)"
                base_str = "captured" if base_robot is not None else "waiting"
                print(
                    f"exec={avg_exec_ms:5.2f} ms avg | "
                    f"{rate_hz:6.1f} Hz (target {TARGET_RATE_HZ:.0f}) | "
                    f"rx={pose.received_count}, rejected={pose.rejected_count} | "
                    f"valid={pose.valid} open={pose.grip_open} close={pose.grip_close} "
                    f"(cum 1s={pose.valid_one_count}, "
                    f"0s={pose.valid_zero_count}) | "
                    f"sent={cmd_sent_count}/{cycle_count} | "
                    f"echo={windows_echo_sent_count}/{cycle_count} | "
                    f"base={base_str} | "
                    f"F=({Fx:7.2f}, {Fy:7.2f}, {Fz:7.2f}) N  Tz={Tz:6.2f} Nm "
                    f"(unused) | "
                    f"target=({Gx_new:.4f}, {Gy_new:.4f}, {Gz_new:.4f}) m, "
                    f"yaw={Yaw_new:6.2f} deg | "
                    f"UDP: x={pose.x_mm:.3f}, y={pose.y_mm:.3f}, "
                    f"z={pose.z_mm:.3f}, roll={pose.roll_deg:.3f}, "
                    f"val={pose.valid}, raw=\"{udp_raw}\""
                )
                if config.force_world:
                    # Ground truth for the Windows-side question: the world-frame
                    # force S we actually send, plus the gripper euler used to
                    # rotate it. Sweep teleop yaw and watch S: if it stays
                    # constant, force-world removes the live yaw correctly.
                    print(
                        f"[force-world] sent S=({echo_Fx:7.3f}, {echo_Fy:7.3f}, "
                        f"{echo_Fz:7.3f}) N | rot euler e0(yaw)={math.degrees(cur_e0):7.2f} "
                        f"e1={math.degrees(cur_e1):6.2f} e2(tilt)={math.degrees(cur_e2):7.2f} deg"
                    )
                cycle_count = 0
                exec_time_sum_s = 0.0
                cmd_sent_count = 0
                windows_echo_sent_count = 0
                last_print_time = now

    except KeyboardInterrupt:
        print("\nStopping admittance controller.")
    except Exception as error:
        print(f"An error occurred: {error}")
    finally:
        windows_listener.stop()
        recv_sock.close()
        send_sock.close()
        windows_send_sock.close()
        record_sock.close()
        csv_logger.close()
        robot_logger.close()
        if force_plotter is not None:
            force_plotter.stop()
        print("Sockets closed.")


if __name__ == "__main__":
    start_admittance_controller(parse_args())
