#!/usr/bin/env python3
"""Policy client for real FANUC testing.

Keys:
  Space  start policy rollout
  o      open gripper
  c      close gripper (soft grasp)
  r      stop rollout and return to anchor
  p      stop/save rollout, move to picture anchor, capture D435 image
  t/f/d  label stopped rollout as success/failure/discard
  q/Esc  quit
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import pickle
import re
import shlex
import shutil
import socket
import struct
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from fanucController import FANUCController
if TYPE_CHECKING:
    from recording.episode_recorder import RealSenseEpisodeRecorder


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
FORCE_WINDOW = 64
# Rolling observation history for memory policies. The deque is sized from the
# checkpoint config in main(), so long state histories are not silently capped.
MIN_GRIPPER_YAW_DEG = -180.0
MAX_GRIPPER_YAW_DEG = 180.0

GRIPPER_CONTROL_SCRIPT = REPO_ROOT / "control_gripper" / "test-gripper-controller.py"
GRIPPER_BASE_COMMAND = [
    sys.executable,
    str(GRIPPER_CONTROL_SCRIPT),
    "--no-sudo",
    "--enable-motor",
    "--speed", "80.0",
    "--current", "0.4",
    "--motion-settle-sec", "0.1",
]


def build_gripper_command(action: str) -> list[str]:
    """Build the same open/soft-close commands used by the robot controller."""
    if action == "open":
        return GRIPPER_BASE_COMMAND + ["--position", "130.0", "--no-loop"]
    if action == "close":
        return GRIPPER_BASE_COMMAND + [
            "--open-position", "130.0",
            "--close-position", "0.0",
            "--grasp-soft",
            "--grasp-step-mm", "5.0",
            "--contact-current-threshold", "0.05",
            "--close-only",
        ]
    raise ValueError(f"unsupported gripper action: {action}")


class GripperKeyController:
    """Serialize manual/policy commands and track the last successful command.

    This is a commanded holding state, not a measured jaw position. An initial
    state must be declared or established by a successful manual command.
    """

    def __init__(self, initial_state: str | None = None) -> None:
        if initial_state not in (None, "open", "closed"):
            raise ValueError("initial gripper state must be open or closed")
        self._lock = threading.Lock()
        self._busy = False
        self._state = None if initial_state is None else float(initial_state == "closed")
        self._failed_action: str | None = None
        self._last_status = "GRIPPER READY"

    @property
    def state(self) -> float | None:
        with self._lock:
            return self._state

    @property
    def failed(self) -> bool:
        with self._lock:
            return self._failed_action is not None

    @property
    def status(self) -> str:
        with self._lock:
            return self._last_status

    def trigger_policy(self, value: float) -> bool:
        """Apply hysteresis; keep the current state between 0.4 and 0.6."""
        if not math.isfinite(value):
            raise ValueError("gripper action must be finite")
        if value >= 0.6:
            return self.trigger("close", policy=True)
        if value <= 0.4:
            return self.trigger("open", policy=True)
        return False

    def trigger(self, action: str, *, policy: bool = False) -> bool:
        command = build_gripper_command(action)
        target_state = float(action == "close")
        with self._lock:
            if policy and (self._state == target_state or self._failed_action is not None):
                return False
            if self._busy:
                if not policy:
                    print(f"GRIPPER BUSY: ignored {action}", flush=True)
                return False
            self._busy = True
            self._last_status = f"GRIPPER {action.upper()}: running"
        print(f"[gripper] starting {action}: {shlex.join(command)}", flush=True)
        threading.Thread(
            target=self._run, args=(action, command), daemon=True, name=f"gripper-{action}"
        ).start()
        return True

    def _run(self, action: str, command: list[str]) -> None:
        succeeded = False
        try:
            completed = subprocess.run(command, check=False, capture_output=True, text=True, timeout=30.0)
            for line in completed.stdout.splitlines():
                print(f"[gripper][stdout] {line}", flush=True)
            for line in completed.stderr.splitlines():
                print(f"[gripper][stderr] {line}", flush=True)
            if completed.returncode == 0:
                succeeded = True
                result = f"GRIPPER {action.upper()}: complete"
            else:
                result = f"GRIPPER {action.upper()}: failed (exit {completed.returncode})"
        except Exception as error:
            result = f"GRIPPER {action.upper()}: failed ({error})"
        with self._lock:
            if succeeded:
                self._state = float(action == "close")
                self._failed_action = None
            else:
                # A failed command may have moved partially. Require a manual
                # recovery rather than repeatedly issuing policy commands.
                self._failed_action = action
            self._last_status = result
            self._busy = False
        print(result, flush=True)


def handle_gripper_key(key: int, gripper: GripperKeyController) -> str | None:
    if key == ord("o"):
        gripper.trigger("open")
        return gripper.status
    if key == ord("c"):
        gripper.trigger("close")
        return gripper.status
    return None


def wrap_degrees(angle_deg: float) -> float:
    return (float(angle_deg) + 180.0) % 360.0 - 180.0


def normalize_compensation_yaw(angle_deg: float) -> float:
    angle_deg = float(angle_deg)
    if MIN_GRIPPER_YAW_DEG <= angle_deg <= MAX_GRIPPER_YAW_DEG:
        return angle_deg
    yaw = wrap_degrees(angle_deg)
    if yaw == -180.0 and angle_deg > 0:
        return 180.0
    return yaw


class WireForceCompensator:
    def __init__(self, table: list[dict]) -> None:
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
    def from_json(cls, path: Path) -> "WireForceCompensator":
        path = path.expanduser().resolve()
        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        table = payload.get("compensation_table")
        if not isinstance(table, list):
            raise ValueError(f"{path} does not contain compensation_table")
        return cls(table)

    def force_at(self, yaw_deg: float) -> tuple[float, float, float]:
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

    def corrected(self, yaw_deg: float, fx: float, fy: float, fz: float) -> tuple[float, float, float]:
        wire_fx, wire_fy, wire_fz = self.force_at(yaw_deg)
        return float(fx) - wire_fx, float(fy) - wire_fy, float(fz) - wire_fz


@dataclass
class RobotState:
    x: float
    y: float
    z: float
    vx: float
    vy: float
    vz: float
    fx: float
    fy: float
    fz: float
    tx: float
    ty: float
    tz: float
    corrected_fx: float
    corrected_fy: float
    corrected_fz: float
    yaw_deg: float
    received_perf: float


@dataclass(frozen=True)
class AnchorPose:
    x: float
    y: float
    z: float
    yaw_deg: float


class DeployRobotLogger:
    def __init__(self) -> None:
        self.path: Path | None = None
        self.episode_dir: Path | None = None
        self.file: object | None = None
        self.writer: csv.writer | None = None
        self.row_index = 0

    @property
    def active(self) -> bool:
        return self.writer is not None

    def start(self, episode_dir: Path) -> None:
        if self.active:
            return
        self.episode_dir = episode_dir
        self.path = episode_dir / "robot_force.csv"
        self.file = self.path.open("w", newline="", encoding="utf-8")
        self.writer = csv.writer(self.file)
        self.writer.writerow(
            [
                "row_index",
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
                "corrected_Fx_N",
                "corrected_Fy_N",
                "corrected_Fz_N",
                "Tx_Nm",
                "Ty_Nm",
                "Tz_Nm",
                "force_magnitude_N",
                "yaw_deg",
            ]
        )
        self.file.flush()
        self.row_index = 0

    def log(self, robot: RobotState | None) -> None:
        if self.writer is None or self.file is None or robot is None:
            return
        force_mag = math.sqrt(robot.fx * robot.fx + robot.fy * robot.fy + robot.fz * robot.fz)
        self.writer.writerow(
            [
                self.row_index,
                time.time_ns(),
                time.perf_counter_ns(),
                robot.x,
                robot.y,
                robot.z,
                robot.vx,
                robot.vy,
                robot.vz,
                robot.fx,
                robot.fy,
                robot.fz,
                robot.corrected_fx,
                robot.corrected_fy,
                robot.corrected_fz,
                robot.tx,
                robot.ty,
                robot.tz,
                force_mag,
                robot.yaw_deg,
            ]
        )
        self.row_index += 1

    def stop(self) -> None:
        if self.file is not None:
            self.file.flush()
            self.file.close()
        self.file = None
        self.writer = None
        self.path = None
        self.episode_dir = None


def summarize_deploy_force(episode_dir: Path) -> str:
    force_path = episode_dir / "robot_force.csv"
    if not force_path.exists():
        return "force unavailable"

    values: list[float] = []
    try:
        with force_path.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                raw_value = row.get("force_magnitude_N", "")
                if raw_value == "":
                    continue
                values.append(float(raw_value))
    except (OSError, ValueError):
        return "force unavailable"

    if not values:
        return "force unavailable"

    forces = np.asarray(values, dtype=np.float64)
    return f"force mean={float(np.mean(forces)):.2f}N std={float(np.std(forces)):.2f}N"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Press Space to execute one policy chunk on the FANUC robot.")
    parser.add_argument("--anchor", type=Path, required=True, help="explicit anchor.json path for deployment start pose")
    parser.add_argument(
        "--picture-anchor",
        type=Path,
        default=None,
        help=(
            "optional explicit picture_anchor.json path. If omitted, the client looks for "
            "a picture_anchor entry in --anchor, then picture_anchor.json next to --anchor."
        ),
    )
    parser.add_argument("--policy-host", default="127.0.0.1")
    parser.add_argument("--policy-port", type=int, default=9555)
    parser.add_argument(
        "--n-obs-steps",
        type=int,
        default=1,
        help="number of state observation steps expected by the policy; history is front-padded on startup",
    )
    parser.add_argument(
        "--n-image-obs-steps",
        type=int,
        default=1,
        help="number of image observation steps expected by the policy; normally read from the config",
    )
    parser.add_argument("--exec-steps", type=int, default=8)
    parser.add_argument(
        "--history-padding", choices=("auto", "current", "first"), default="auto",
        help="auto reads checkpoint padding from the server; current supports legacy checkpoints; first repeats the oldest observation",
    )
    parser.add_argument(
        "--initial-gripper-state", choices=("open", "closed"), default=None,
        help="declare the existing gripper state (does not move it); otherwise use o/c before starting an 8D policy",
    )
    parser.add_argument(
        "--space-mode",
        choices=("continuous", "chunk"),
        default="continuous",
        help=(
            "continuous: Space starts repeated predict/execute chunks until r; "
            "chunk: each Space executes only one chunk"
        ),
    )
    parser.add_argument(
        "--action-mode",
        choices=("absolute", "delta"),
        default="delta",
        help="interpret policy output as absolute target poses or position deltas from the rollout state",
    )
    parser.add_argument("--control-hz", type=float, default=5.0)
    parser.add_argument(
        "--force-limit-n",
        type=float,
        default=50.0,
        help=(
            "safety force cap in N during policy rollout: if the raw force "
            "magnitude |F| exceeds this, the rollout stops and the robot returns "
            "to the start anchor. Set 0 to disable. Independent of the ~75N "
            "hardware e-stop."
        ),
    )
    parser.add_argument(
        "--fresh-frame-timeout-s",
        type=float,
        default=2.0,
        help="maximum time to wait for fresh D435/D405 frames before pausing rollout",
    )
    parser.add_argument("--yaw-deg", type=float, default=0.0)
    parser.add_argument(
        "--lock-yaw",
        type=float,
        default=None,
        metavar="DEG",
        help=(
            "ignore the policy's yaw output and command a fixed gripper yaw (degrees) "
            "on every step. Use this when the gripper was physically locked during data "
            "collection (so the policy learned noisy/varying yaw from the un-executed "
            "pen yaw in the training labels). Set DEG to the orientation the gripper was "
            "held at while collecting. Position is still driven by the policy; only yaw "
            "is overridden. Anchor returns also use this fixed yaw."
        ),
    )
    parser.add_argument(
        "--pipeline",
        action="store_true",
        help=(
            "asynchronous receding-horizon execution (continuous space-mode only): "
            "keep streaming waypoints at control rate while the NEXT chunk is inferred "
            "in a background thread; when it arrives, skip the steps already executed "
            "and switch. Removes the stop-and-go pause between chunks entirely "
            "(standard real-time chunking deployment)."
        ),
    )
    parser.add_argument(
        "--replan-steps",
        type=int,
        default=2,
        help="pipeline mode: launch a new inference every N executed steps (lower = fresher actions)",
    )
    parser.add_argument(
        "--rtc",
        action="store_true",
        help=(
            "pipeline mode: real-time chunking. Each request also sends which returned chunk is executing "
            "(chunk_id), its index executed at the observation (start) and --rtc-delay-steps; a server that supports "
            "it (policy_learning/asat/policy_server.py) returns a chunk whose first steps continue the executing one. "
            "Without --rtc the pipeline is naive async (unchanged)."
        ),
    )
    parser.add_argument(
        "--rtc-delay-steps",
        type=int,
        default=2,
        help="RTC: control steps expected to run during one inference (>= measured latency x control rate)",
    )
    parser.add_argument(
        "--rotation-encoding",
        choices=("quat", "yaw"),
        default="quat",
        help=(
            "rotation representation the policy was trained with. 'quat' (default): "
            "7D actions [x,y,z,qx,qy,qz,qw] and 9D state with a z-axis quaternion. "
            "'yaw': 4D actions [x,y,z,yaw_deg] and 6D state with a scalar yaw in "
            "degrees. MUST match the dataset conversion "
            "(convert_fanuc_batch_to_robopolicy.py --rotation-encoding)."
        ),
    )
    parser.add_argument(
        "--replay-episode",
        type=Path,
        default=None,
        help=(
            "recorded raw episode dir (with robot_control.csv). When set, Space first "
            "REPLAYS the recorded commanded trajectory (paced by its t_perf_ns); press "
            "Space again mid-replay to hand control to the policy from that point on "
            "(r aborts the replay). Use this to warm-start the task and test whether "
            "the policy can continue from the middle (e.g. after the first letter)."
        ),
    )
    parser.add_argument("--replay-speed", type=float, default=1.0,
                        help="replay speed multiplier for --replay-episode (1.0 = original)")
    parser.add_argument(
        "--stream-hz",
        type=float,
        default=0.0,
        help=(
            "if > 0 (e.g. 30), linearly interpolate between consecutive waypoints and "
            "stream sub-targets at this rate instead of one sparse target per control "
            "step. Training commands streamed quasi-continuously (~125Hz), so sparse "
            "5Hz targets make the robot step-and-settle (dwell mark) at every waypoint; "
            "interpolation restores continuous motion and passes exactly through each "
            "waypoint (no corner cutting). 0 disables (legacy behavior)."
        ),
    )
    parser.add_argument("--max-step-m", type=float, default=0.12)
    parser.add_argument("--return-step-m", type=float, default=0.01)
    parser.add_argument("--anchor-tolerance-m", type=float, default=0.01)
    parser.add_argument(
        "--picture",
        action="store_true",
        help=(
            "after the normal return to --anchor completes, capture one D435 image "
            "and save it into the deployment episode directory"
        ),
    )
    parser.add_argument("--external-serial", default=None)
    parser.add_argument("--wrist-serial", default=None)
    parser.add_argument(
        "--record-root",
        type=Path,
        default=None,
        help="optional directory for deployment recordings; Space starts recording and r stops/saves",
    )
    parser.add_argument(
        "--wire-force-compensation-json",
        type=Path,
        default=None,
        help=(
            "optional wire_force_yaw_compensation.json. When set, policy force input "
            "uses corrected_F = raw_F - wire_F(yaw). Without it, corrected_F equals raw_F."
        ),
    )
    return parser.parse_args()


def anchor_from_payload(payload: dict, *, source: Path) -> AnchorPose:
    try:
        return AnchorPose(
            x=float(payload.get("x_m", payload.get("x"))),
            y=float(payload.get("y_m", payload.get("y"))),
            z=float(payload.get("z_m", payload.get("z"))),
            yaw_deg=float(payload.get("yaw_deg", payload.get("yaw", 0.0))),
        )
    except (TypeError, ValueError) as error:
        raise ValueError(f"invalid anchor file {source}: expected x_m/y_m/z_m/yaw_deg") from error


def load_anchor(path: Path) -> AnchorPose:
    resolved = path.expanduser().resolve()
    with resolved.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    return anchor_from_payload(payload, source=resolved)


def load_picture_anchor(anchor_path: Path, picture_anchor_path: Path | None = None) -> AnchorPose | None:
    if picture_anchor_path is not None:
        resolved_picture_anchor_path = picture_anchor_path.expanduser().resolve()
        with resolved_picture_anchor_path.open("r", encoding="utf-8") as f:
            picture_payload = json.load(f)
        return anchor_from_payload(picture_payload, source=resolved_picture_anchor_path)

    anchor_path = anchor_path.expanduser().resolve()
    with anchor_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    embedded = payload.get("picture_anchor")
    if isinstance(embedded, dict):
        return anchor_from_payload(embedded, source=anchor_path)

    picture_anchor_path = anchor_path.parent / "picture_anchor.json"
    if not picture_anchor_path.exists():
        return None
    with picture_anchor_path.open("r", encoding="utf-8") as f:
        picture_payload = json.load(f)
    return anchor_from_payload(picture_payload, source=picture_anchor_path)


def recv_exact(conn: socket.socket, nbytes: int) -> bytes:
    chunks = []
    remaining = nbytes
    while remaining > 0:
        chunk = conn.recv(remaining)
        if not chunk:
            raise ConnectionError("policy server closed connection")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def recv_msg(conn: socket.socket) -> object:
    header = recv_exact(conn, 8)
    (size,) = struct.unpack("<Q", header)
    return pickle.loads(recv_exact(conn, int(size)))


def send_msg(conn: socket.socket, payload: object) -> None:
    data = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
    conn.sendall(struct.pack("<Q", len(data)) + data)


def yaw_to_quat(yaw_deg: float) -> np.ndarray:
    half = math.radians(float(yaw_deg)) * 0.5
    return np.asarray([0.0, 0.0, math.sin(half), math.cos(half)], dtype=np.float32)


def wrap_yaw_deg(yaw_deg: float) -> float:
    return (float(yaw_deg) + 180.0) % 360.0 - 180.0


def quat_to_yaw_deg(quat: np.ndarray) -> float:
    q = np.asarray(quat, dtype=np.float64)
    if q.shape != (4,) or not np.isfinite(q).all():
        raise ValueError("expected a finite xyzw quaternion")
    norm = float(np.linalg.norm(q))
    if not math.isfinite(norm) or norm < 1e-6:
        raise ValueError("quaternion norm is too small or non-finite")
    x, y, z, w = q / norm
    return math.degrees(math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


# Rotation representation used by policy action/state vectors. It is selected
# by --rotation-encoding in main() and must match the training dataset.
ROTATION_ENCODING = "quat"


def rotation_dim() -> int:
    return 1 if ROTATION_ENCODING == "yaw" else 4


def yaw_to_rot(yaw_deg: float) -> np.ndarray:
    if ROTATION_ENCODING == "yaw":
        return np.asarray([float(yaw_deg)], dtype=np.float32)
    return yaw_to_quat(yaw_deg)


def rot_to_yaw_deg(rot: np.ndarray) -> float:
    flat = np.asarray(rot, dtype=np.float32).reshape(-1)
    if ROTATION_ENCODING == "yaw":
        return float(flat[0])
    return quat_to_yaw_deg(flat)


def make_policy_state(robot: RobotState, gripper: GripperKeyController | None = None) -> np.ndarray:
    grip_state = 0.0 if gripper is None else gripper.state
    if grip_state is None:
        raise ValueError("gripper state unknown; declare --initial-gripper-state or complete an o/c command")
    return np.concatenate(
        [
            np.asarray([robot.x, robot.y, robot.z], dtype=np.float32),
            yaw_to_rot(robot.yaw_deg),
            np.asarray([grip_state, 0.0], dtype=np.float32),
        ],
        axis=0,
    )


def snapshot_obs(
    obs_buf: deque[tuple[np.ndarray, np.ndarray, np.ndarray, float]] | None,
    recorder: "RealSenseEpisodeRecorder | None",
    robot: RobotState | None,
    gripper: GripperKeyController | None = None,
) -> None:
    """Append (external_bgr, wrist_bgr, state, t_perf) for the CURRENT policy step."""
    if obs_buf is None or recorder is None or robot is None:
        return
    external_bgr, wrist_bgr = recorder.latest_images()
    if external_bgr is None or wrist_bgr is None:
        return
    obs_buf.append((external_bgr, wrist_bgr, make_policy_state(robot, gripper), time.perf_counter()))


def padded_observation_history(history: list | deque, steps: int, mode: str = "current") -> list:
    """Match the checkpoint's startup padding without altering recorded history."""
    if mode not in ("current", "first"):
        raise ValueError(f"unsupported history padding {mode!r}")
    required = max(1, int(steps))
    items = list(history)[-required:]
    if not items:
        return []
    if len(items) < required:
        padding = items[-1] if mode == "current" else items[0]
        items = [padding] * (required - len(items)) + items
    return items


def gripper_rollout_error(args: argparse.Namespace) -> str | None:
    gripper = getattr(args, "gripper", None)
    if gripper is not None and (gripper.state is None or gripper.failed):
        return f"GRIPPER ERROR: state unknown; complete an o/c command before rollout ({gripper.status})"
    return None


def configure_policy_client(args: argparse.Namespace, info: dict, gripper: GripperKeyController) -> None:
    """Use checkpoint dimensions so long histories and gripper inputs agree."""
    if not isinstance(info, dict) or not info.get("ok"):
        raise ValueError(f"policy server did not provide checkpoint info: {info!r}")
    pose_dim = 3 + rotation_dim()
    action_dim = int(info.get("action_dim", 0))
    if action_dim not in (pose_dim, pose_dim + 1):
        raise ValueError(
            f"checkpoint action_dim={action_dim} is incompatible with --rotation-encoding {ROTATION_ENCODING}"
        )
    state_steps = int(info.get("n_state_obs_steps", info.get("n_obs_steps", args.n_obs_steps)))
    image_steps = int(info.get("n_image_obs_steps", args.n_image_obs_steps))
    if min(state_steps, image_steps) < 1:
        raise ValueError("checkpoint observation history lengths must be positive")
    args.n_obs_steps = state_steps
    args.n_image_obs_steps = image_steps
    if args.history_padding == "auto":
        padding = info.get("history_padding", "current")
        if padding not in ("current", "first"):
            raise ValueError(f"unsupported checkpoint history padding {padding!r}")
        args.history_padding = padding
    # Legacy pose-only checkpoints were trained with two zero gripper channels.
    args.gripper = gripper if action_dim == pose_dim + 1 else None
    args.policy_action_dim = action_dim


def push_force_sample(force_buf: deque[np.ndarray], robot: RobotState) -> None:
    force_buf.append(
        np.asarray(
            [
                robot.corrected_fx,
                robot.corrected_fy,
                robot.corrected_fz,
                robot.tx,
                robot.ty,
                robot.tz,
            ],
            dtype=np.float32,
        )
    )


def make_force_window(force_buf: deque[np.ndarray]) -> np.ndarray:
    if not force_buf:
        raise RuntimeError("force buffer is empty; wait for RTOS force samples before inference")
    arr = np.asarray(force_buf, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 6:
        raise RuntimeError(f"force buffer has invalid shape {arr.shape}, expected (n, 6)")
    if arr.shape[0] < FORCE_WINDOW:
        pad = np.repeat(arr[:1], FORCE_WINDOW - arr.shape[0], axis=0)
        arr = np.concatenate([pad, arr], axis=0)
    return arr[-FORCE_WINDOW:].astype(np.float32, copy=False)


def latest_robot_state(
    recv_sock: socket.socket,
    yaw_deg: float,
    previous: RobotState | None,
    *,
    force_buf: deque[np.ndarray] | None = None,
    wire_compensator: WireForceCompensator | None = None,
) -> RobotState | None:
    newest = previous
    while True:
        try:
            data, addr = recv_sock.recvfrom(1024)
        except BlockingIOError:
            break
        if addr[0] != SERVER_IP or addr[1] != SERVER_SEND_PORT or len(data) != RECEIVED_BYTES:
            continue
        unpacked = struct.unpack(RECEIVED_FORMAT, data)
        raw_fx = float(unpacked[18])
        raw_fy = float(unpacked[19])
        raw_fz = float(unpacked[20])
        if wire_compensator is None:
            corrected_fx, corrected_fy, corrected_fz = raw_fx, raw_fy, raw_fz
        else:
            corrected_fx, corrected_fy, corrected_fz = wire_compensator.corrected(yaw_deg, raw_fx, raw_fy, raw_fz)
        newest = RobotState(
            x=float(unpacked[0]),
            y=float(unpacked[1]),
            z=float(unpacked[2]),
            vx=float(unpacked[12]),
            vy=float(unpacked[13]),
            vz=float(unpacked[14]),
            fx=raw_fx,
            fy=raw_fy,
            fz=raw_fz,
            tx=float(unpacked[21]),
            ty=float(unpacked[22]),
            tz=float(unpacked[23]),
            corrected_fx=corrected_fx,
            corrected_fy=corrected_fy,
            corrected_fz=corrected_fz,
            yaw_deg=float(yaw_deg),
            received_perf=time.perf_counter(),
        )
        if force_buf is not None:
            push_force_sample(force_buf, newest)
    return newest


def validate_chunk(actions: np.ndarray, robot: RobotState, args: argparse.Namespace) -> tuple[bool, str]:
    actions = np.asarray(actions)
    pose_dim = 3 + rotation_dim()
    if actions.ndim != 2 or actions.shape[1] not in (pose_dim, pose_dim + 1):
        return False, f"invalid action shape {actions.shape}; expected (N, {pose_dim}) or (N, {pose_dim + 1})"
    prev_pos = np.asarray([robot.x, robot.y, robot.z], dtype=np.float32)
    for i, action in enumerate(actions):
        if not np.isfinite(action).all():
            return False, f"step {i}: action contains NaN/Inf"
        try:
            rot_to_yaw_deg(action[3:pose_dim])
        except ValueError as error:
            return False, f"step {i}: {error}"
        pos = np.asarray(action[:3], dtype=np.float32)
        step_m = float(np.linalg.norm(pos - prev_pos))
        if step_m > float(args.max_step_m):
            return False, f"step {i}: position jump {step_m:.4f} m > {args.max_step_m:.4f} m"
        prev_pos = pos
    return True, "ok"


def actions_to_absolute(actions: np.ndarray, robot: RobotState, action_mode: str) -> np.ndarray:
    if action_mode == "absolute":
        return np.asarray(actions, dtype=np.float32)
    if action_mode != "delta":
        raise ValueError(f"unsupported action_mode={action_mode!r}")

    absolute_actions: list[np.ndarray] = []
    current_pos = np.asarray([robot.x, robot.y, robot.z], dtype=np.float32)
    current_yaw = float(robot.yaw_deg)
    for action in np.asarray(actions, dtype=np.float32):
        pos = current_pos + np.asarray(action[:3], dtype=np.float32)
        delta_yaw = rot_to_yaw_deg(action[3 : 3 + rotation_dim()])
        yaw = wrap_yaw_deg(current_yaw + delta_yaw)
        absolute_actions.append(np.concatenate([pos, yaw_to_rot(yaw), action[3 + rotation_dim():]], axis=0))
        current_pos = pos
        current_yaw = yaw
    return np.asarray(absolute_actions, dtype=np.float32)


def rejection_with_raw_action(reason: str, raw_actions: np.ndarray, action_mode: str) -> str:
    if action_mode != "delta":
        return f"REJECTED: {reason}"

    step = None
    parts = reason.split(":", 1)
    if parts and parts[0].strip().startswith("step "):
        try:
            step = int(parts[0].strip().split()[1])
        except (IndexError, ValueError):
            step = None
    if step is None or not (0 <= step < raw_actions.shape[0]):
        return f"REJECTED: {reason}"

    raw = np.asarray(raw_actions[step], dtype=np.float32)
    delta_yaw = rot_to_yaw_deg(raw[3 : 3 + rotation_dim()])
    return (
        f"REJECTED: {reason} | "
        f"raw_delta_step_{step}=[dx={raw[0]:.5f}, dy={raw[1]:.5f}, dz={raw[2]:.5f}, "
        f"dyaw={delta_yaw:.2f}deg]"
    )


def send_action(
    send_sock: socket.socket,
    controller: FANUCController,
    robot: RobotState,
    action: np.ndarray,
    lock_yaw: float | None = None,
) -> float:
    x, y, z = [float(v) for v in action[:3]]
    if lock_yaw is None:
        yaw_deg = wrap_yaw_deg(rot_to_yaw_deg(action[3 : 3 + rotation_dim()]))
    else:
        # Gripper was physically locked during collection, so the policy's yaw
        # output is unreliable. Command the fixed yaw instead; position still
        # comes from the policy action.
        yaw_deg = wrap_yaw_deg(float(lock_yaw))
    udp_cmd = controller.fanucXYZYawConverter(
        x,
        y,
        z,
        math.radians(yaw_deg),
        robot.x,
        robot.y,
        robot.z,
        robot.fx,
        robot.fy,
        robot.fz,
        robot.vx,
        robot.vy,
        robot.vz,
    )
    send_sock.sendto(struct.pack(SEND_FORMAT, *udp_cmd), (SERVER_IP, SERVER_RECV_PORT))
    return yaw_deg


def send_waypoint(
    *,
    send_sock: socket.socket,
    recv_sock: socket.socket,
    controller: FANUCController,
    robot: RobotState,
    prev_target: np.ndarray | None,
    action: np.ndarray,
    args: argparse.Namespace,
    force_buf: deque[np.ndarray] | None,
    wire_compensator: WireForceCompensator | None,
    preview_recorder: RealSenseEpisodeRecorder | None,
    preview_status: str,
    counts_text: str,
) -> tuple[RobotState, float, int | None]:
    """Send one waypoint, either as a single sparse target (legacy) or as a
    linear sub-target stream from prev_target at --stream-hz.

    Occupies exactly one control period (1/control_hz). Returns the freshest
    robot state, the commanded yaw, and any pressed key.
    """
    dt = 1.0 / float(args.control_hz)
    pose_dim = 3 + rotation_dim()
    action = np.asarray(action, dtype=np.float32)
    # Decode/validate before issuing either a robot or gripper command.
    target_yaw = rot_to_yaw_deg(action[3:pose_dim])
    if action.ndim != 1 or action.size not in (pose_dim, pose_dim + 1) or not np.isfinite(action).all():
        raise ValueError(f"invalid waypoint shape/values: {action.shape}")
    gripper = getattr(args, "gripper", None)
    if action.size == pose_dim + 1 and gripper is not None:
        gripper.trigger_policy(float(action[pose_dim]))
    stream_hz = float(getattr(args, "stream_hz", 0.0) or 0.0)
    if stream_hz > float(args.control_hz) and prev_target is not None:
        n_sub = max(1, int(round(stream_hz / float(args.control_hz))))
        dt_sub = dt / n_sub
        yaw = float(args.yaw_deg)
        previous_yaw = rot_to_yaw_deg(np.asarray(prev_target)[3:pose_dim])
        current = robot
        for j in range(1, n_sub + 1):
            refreshed = latest_robot_state(
                recv_sock, yaw, current, force_buf=force_buf, wire_compensator=wire_compensator
            )
            if refreshed is not None:
                current = refreshed
            a = j / n_sub
            # Interpolate the commanded yaw, not quaternion components. Keep
            # the finite command interval (no wrap through the wrist limit).
            # Gripper is discrete and was dispatched once above; it is never
            # interpolated, including when the initial pose has no gripper dim.
            sub = np.concatenate([
                np.asarray(prev_target[:3]) * (1.0 - a) + action[:3] * a,
                yaw_to_rot(previous_yaw * (1.0 - a) + target_yaw * a),
            ]).astype(np.float32)
            yaw = send_action(send_sock, controller, current, sub, lock_yaw=args.lock_yaw)
            key = sleep_with_optional_preview(dt_sub, preview_recorder, preview_status, counts_text)
            if key is not None:
                return replace(current, yaw_deg=float(yaw)), yaw, key
        return replace(current, yaw_deg=float(yaw)), yaw, None
    yaw = send_action(send_sock, controller, robot, action, lock_yaw=args.lock_yaw)
    key = sleep_with_optional_preview(dt, preview_recorder, preview_status, counts_text)
    return replace(robot, yaw_deg=float(yaw)), yaw, key


def anchor_action(anchor: AnchorPose) -> np.ndarray:
    return np.concatenate(
        [
            np.asarray([anchor.x, anchor.y, anchor.z], dtype=np.float32),
            yaw_to_rot(anchor.yaw_deg),
        ],
        axis=0,
    )


def anchor_distance(robot: RobotState, anchor: AnchorPose) -> float:
    return float(np.linalg.norm(np.asarray([robot.x - anchor.x, robot.y - anchor.y, robot.z - anchor.z])))


def build_anchor_return_actions(robot: RobotState, anchor: AnchorPose, step_m: float) -> np.ndarray:
    start = np.asarray([robot.x, robot.y, robot.z], dtype=np.float32)
    target = np.asarray([anchor.x, anchor.y, anchor.z], dtype=np.float32)
    start_yaw = wrap_yaw_deg(float(robot.yaw_deg))
    target_yaw = wrap_yaw_deg(float(anchor.yaw_deg))
    # Interpolate directly between the two in-range endpoints rather than taking
    # the shortest wrapped delta. The shortest path can cross +/-180 and leave
    # the [MIN_GRIPPER_YAW_DEG, MAX_GRIPPER_YAW_DEG] joint range, which commands
    # the same orientation as angle +/- 360 and exceeds the rotation limit. A
    # linear interp between two values already in [-180, 180] never leaves that
    # range (it takes the longer way around only when the short way would cross
    # the limit, which is the only path a hard +/-180 joint can follow).
    yaw_delta = target_yaw - start_yaw
    min_step = max(float(step_m), 1e-4)

    waypoints = []

    # Stage 1: change only Z until we match the anchor height.
    z_target = np.asarray([start[0], start[1], target[2]], dtype=np.float32)
    if not np.allclose(z_target, start):
        waypoints.append(z_target)

    # Stage 2: with X held fixed, move in the Y/Z plane to the anchor point.
    yz_target = np.asarray([start[0], target[1], target[2]], dtype=np.float32)
    if not np.allclose(yz_target, waypoints[-1] if waypoints else start):
        waypoints.append(yz_target)

    # Final correction in case anchor X differs and we still need the exact pose.
    if not np.allclose(target, waypoints[-1] if waypoints else start):
        waypoints.append(target)

    actions = []
    total_dist = 0.0
    segment_starts = [start] + waypoints[:-1]
    for segment_start, segment_end in zip(segment_starts, waypoints):
        total_dist += float(np.linalg.norm(segment_end - segment_start))
    total_dist = max(total_dist, min_step)

    traveled = 0.0
    current = start
    for segment_end in waypoints:
        segment = segment_end - current
        dist = float(np.linalg.norm(segment))
        if dist <= 1e-9:
            current = segment_end
            continue
        steps = max(1, int(math.ceil(dist / min_step)))
        for i in range(1, steps + 1):
            a = i / steps
            pos = current + segment * a
            along_path = traveled + dist * a
            yaw = start_yaw + yaw_delta * (along_path / total_dist)
            actions.append(np.concatenate([pos.astype(np.float32), yaw_to_rot(yaw)], axis=0))
        traveled += dist
        current = segment_end

    return np.asarray(actions, dtype=np.float32)


def load_replay_rows(episode_dir: Path) -> list[dict[str, float]]:
    """cmd_sent==1 rows of a raw recorded episode: recorded targets + timing."""
    csv_path = episode_dir / "robot_control.csv"
    rows: list[dict[str, float]] = []
    with csv_path.open(newline="") as fh:
        for r in csv.DictReader(fh):
            if int(float(r.get("cmd_sent", "0") or 0)) != 1:
                continue
            try:
                rows.append({
                    "t_perf_ns": float(r["t_perf_ns"]),
                    "tx": float(r["target_x_m"]),
                    "ty": float(r["target_y_m"]),
                    "tz": float(r["target_z_m"]),
                })
            except (KeyError, ValueError):
                continue
    if len(rows) < 2:
        raise ValueError(f"{csv_path}: fewer than 2 cmd_sent==1 rows to replay")
    return rows


def run_replay_until_takeover(
    *,
    rows: list[dict[str, float]],
    recv_sock: socket.socket,
    send_sock: socket.socket,
    controller: FANUCController,
    robot: RobotState,
    args: argparse.Namespace,
    recorder: RealSenseEpisodeRecorder,
    obs_buf: deque,
    force_buf: deque[np.ndarray],
    wire_compensator: WireForceCompensator | None,
    counts_text: str = "",
) -> tuple[RobotState | None, str]:
    """Stream the recorded trajectory until the user hands over to the policy.

    Space -> stop replay, return "TAKEOVER" (caller starts the policy rollout;
    obs history was kept warm at the policy's control cadence, so the policy
    sees a valid 2-frame history at the handover point).
    r -> abort replay (hold position).  q/Esc -> quit.
    """
    current: RobotState | None = robot
    dt_snap = 1.0 / float(args.control_hz)
    yaw = wrap_yaw_deg(float(args.lock_yaw)) if args.lock_yaw is not None else float(args.yaw_deg)

    def replay_action(row: dict[str, float]) -> np.ndarray:
        return np.concatenate([
            np.asarray([row["tx"], row["ty"], row["tz"]], dtype=np.float32),
            yaw_to_rot(yaw),
        ])

    # smooth bridge from the current pose to the first recorded target
    first = rows[0]
    bridge_dist = math.dist((current.x, current.y, current.z), (first["tx"], first["ty"], first["tz"]))
    n_bridge = max(1, int(30 * max(1.0, bridge_dist / 0.02)))
    src = np.asarray([current.x, current.y, current.z], dtype=np.float64)
    dst = np.asarray([first["tx"], first["ty"], first["tz"]], dtype=np.float64)
    for j in range(1, n_bridge + 1):
        current = latest_robot_state(recv_sock, yaw, current, force_buf=force_buf,
                                     wire_compensator=wire_compensator) or current
        p = src + (dst - src) * (j / n_bridge)
        args.yaw_deg = send_action(
            send_sock, controller, current,
            np.concatenate([p.astype(np.float32), yaw_to_rot(yaw)]), lock_yaw=args.lock_yaw)
        time.sleep(1.0 / 30.0)

    t0_csv = rows[0]["t_perf_ns"]
    t0_wall = time.perf_counter()
    last_snap = 0.0
    last_ui = 0.0
    prev = (first["tx"], first["ty"], first["tz"])
    speed = max(float(args.replay_speed), 1e-6)
    for idx, row in enumerate(rows):
        target = (row["tx"], row["ty"], row["tz"])
        if math.dist(prev, target) > float(args.max_step_m):
            return current, f"REPLAY ABORT: row {idx} target jump {math.dist(prev, target) * 1000:.1f} mm"
        # pace by the recorded clock
        target_rel = (row["t_perf_ns"] - t0_csv) / 1e9 / speed
        while (time.perf_counter() - t0_wall) < target_rel:
            time.sleep(0.0005)
        current = latest_robot_state(recv_sock, yaw, current, force_buf=force_buf,
                                     wire_compensator=wire_compensator) or current
        if current is None:
            return None, "REPLAY: LOST ROBOT STATE"
        args.yaw_deg = send_action(send_sock, controller, current, replay_action(row), lock_yaw=args.lock_yaw)
        prev = target

        now = time.perf_counter()
        # keep the policy's obs history warm at its own control cadence
        if now - last_snap >= dt_snap:
            last_snap = now
            snapshot_obs(obs_buf, recorder, current, getattr(args, "gripper", None))
        # UI + keys at ~30Hz
        if now - last_ui >= 0.033:
            last_ui = now
            frac = 100.0 * (idx + 1) / len(rows)
            cv2.imshow("FANUC policy client", overlay_status(
                recorder.preview(),
                f"REPLAYING {frac:.0f}%  (Space=POLICY TAKEOVER, r=abort, q=quit)",
                counts_text,
            ))
            key = cv2.waitKey(1) & 0xFF
            if key == 32:
                return current, "TAKEOVER"
            if key == ord("r"):
                return current, "REPLAY ABORTED (r)"
            if key in (ord("q"), 27):
                return current, "QUIT REQUESTED"
    return current, "REPLAY DONE (no takeover)"


def start_deploy_recording(
    recorder: RealSenseEpisodeRecorder,
    robot_logger: DeployRobotLogger,
    args: argparse.Namespace,
) -> Path | None:
    if args.record_root is None:
        return None
    if recorder.recording:
        return recorder.episode_dir
    record_root = args.record_root.expanduser().resolve()
    record_root.mkdir(parents=True, exist_ok=True)
    episode_id = f"deploy_episode_{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    episode_dir = recorder.start(
        episode_dir=record_root / episode_id,
        episode_id=episode_id,
        command_start_wall_ns=time.time_ns(),
        command_start_perf_ns=time.perf_counter_ns(),
    )
    robot_logger.start(episode_dir)
    return episode_dir


def stop_deploy_recording(recorder: RealSenseEpisodeRecorder, robot_logger: DeployRobotLogger) -> Path | None:
    episode_dir = recorder.episode_dir or robot_logger.episode_dir
    robot_logger.stop()
    if recorder.recording:
        recorder.stop()
    return episode_dir


def save_deploy_outcome(episode_dir: Path, succeeded: bool) -> None:
    outcome = {
        "succeeded": bool(succeeded),
        "label": "success" if succeeded else "failure",
        "t_label_wall_ns": time.time_ns(),
        "t_label_perf_ns": time.perf_counter_ns(),
        "wall_label": datetime.now().isoformat(timespec="milliseconds"),
    }
    with (episode_dir / "outcome.json").open("w", encoding="utf-8") as f:
        json.dump(outcome, f, indent=2)

    metadata_path = episode_dir / "metadata.json"
    if metadata_path.exists():
        with metadata_path.open("r", encoding="utf-8") as f:
            metadata = json.load(f)
    else:
        metadata = {"episode_dir": str(episode_dir)}
    metadata["deployment_outcome"] = outcome
    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)


def count_deploy_outcomes(record_root: Path | None) -> tuple[int, int, int]:
    if record_root is None:
        return 0, 0, 0
    root = record_root.expanduser().resolve()
    if not root.exists():
        return 0, 0, 0

    success = 0
    failure = 0
    unlabeled = 0
    for episode_dir in sorted(root.iterdir()):
        if not episode_dir.is_dir():
            continue
        outcome_path = episode_dir / "outcome.json"
        if not outcome_path.exists():
            unlabeled += 1
            continue
        try:
            with outcome_path.open("r", encoding="utf-8") as f:
                outcome = json.load(f)
        except (OSError, json.JSONDecodeError):
            unlabeled += 1
            continue

        label = str(outcome.get("label", "")).lower()
        if label == "success" or outcome.get("succeeded") is True:
            success += 1
        elif label == "failure" or outcome.get("succeeded") is False:
            failure += 1
        else:
            unlabeled += 1
    return success, failure, unlabeled


def format_deploy_counts(record_root: Path | None) -> str:
    if record_root is None:
        return ""
    success, failure, unlabeled = count_deploy_outcomes(record_root)
    text = f"current folder: success={success} fail={failure}"
    if unlabeled:
        text += f" unlabeled={unlabeled}"
    return text


def rename_deploy_episode(episode_dir: Path, succeeded: bool) -> Path:
    prefix = "success" if succeeded else "fail"
    stem = episode_dir.name
    for old_prefix in ("deploy_episode_", "success_", "fail_", "failure_"):
        if stem.startswith(old_prefix):
            stem = stem[len(old_prefix) :]
            break

    target = episode_dir.with_name(f"{prefix}_{stem}")
    if target == episode_dir:
        return episode_dir
    if target.exists():
        suffix = 1
        while True:
            candidate = episode_dir.with_name(f"{prefix}_{stem}_{suffix:02d}")
            if not candidate.exists():
                target = candidate
                break
            suffix += 1

    episode_dir.rename(target)
    metadata_path = target / "metadata.json"
    if metadata_path.exists():
        try:
            with metadata_path.open("r", encoding="utf-8") as f:
                metadata = json.load(f)
            metadata["episode_dir"] = str(target)
            metadata["renamed_from"] = str(episode_dir)
            with metadata_path.open("w", encoding="utf-8") as f:
                json.dump(metadata, f, indent=2)
        except (OSError, json.JSONDecodeError):
            pass
    return target


def discard_deploy_episode(episode_dir: Path) -> None:
    if episode_dir.exists():
        shutil.rmtree(episode_dir)


# --- deployment review mode: navigate past rollouts, relabel t/f, delete, replay video ---
def deploy_episode_label(episode_dir: Path) -> str:
    """'success' / 'failure' / 'unlabeled' for a recorded deploy episode."""
    outcome_path = episode_dir / "outcome.json"
    if outcome_path.exists():
        try:
            o = json.loads(outcome_path.read_text())
            if o.get("succeeded") is True or str(o.get("label", "")).lower() == "success":
                return "success"
            if o.get("succeeded") is False or str(o.get("label", "")).lower() == "failure":
                return "failure"
        except (OSError, json.JSONDecodeError):
            pass
    name = episode_dir.name
    if name.startswith("success_"):
        return "success"
    if name.startswith(("fail_", "failure_")):
        return "failure"
    return "unlabeled"


def _episode_time_key(d: Path) -> tuple:
    """Chronological sort key: the YYYYMMDD-HHMMSS stamp in the name (stable across
    relabels that change the success_/fail_ prefix), else the dir mtime."""
    m = re.search(r"(\d{8}-\d{6})", d.name)
    if m:
        return (0, m.group(1))
    try:
        return (1, f"{d.stat().st_mtime:020.3f}")
    except OSError:
        return (2, d.name)


def list_deploy_episodes(record_root: Path | None) -> list[dict]:
    """Episode dirs in the record folder that look like recorded rollouts, sorted
    in time order (oldest first)."""
    if record_root is None:
        return []
    root = record_root.expanduser().resolve()
    if not root.exists():
        return []
    episodes: list[dict] = []
    for d in sorted(root.iterdir(), key=_episode_time_key):
        if not d.is_dir():
            continue
        if not any((d / f).exists() for f in
                   ("external.mp4", "wrist.mp4", "metadata.json", "outcome.json", "robot_force.csv")):
            continue
        episodes.append({"dir": d, "name": d.name, "label": deploy_episode_label(d)})
    return episodes


def play_episode_video(episode_dir: Path, window: str) -> None:
    """Play the episode's external+wrist mp4 side by side until it ends or a key."""
    caps = []
    for name in ("external", "wrist"):
        p = episode_dir / f"{name}.mp4"
        caps.append(cv2.VideoCapture(str(p)) if p.exists() else None)
    if not any(c is not None and c.isOpened() for c in caps):
        return
    fps = 30.0
    for c in caps:
        if c is not None and c.isOpened():
            f = c.get(cv2.CAP_PROP_FPS)
            if f and f > 1:
                fps = f
                break
    delay_ms = max(1, int(1000.0 / fps))
    try:
        while True:
            panels = []
            any_ok = False
            for c in caps:
                frame = None
                if c is not None and c.isOpened():
                    ok, fr = c.read()
                    if ok and fr is not None:
                        frame = fr
                        any_ok = True
                if frame is None:
                    frame = np.zeros((480, 640, 3), dtype=np.uint8)
                elif frame.shape[:2] != (480, 640):
                    frame = cv2.resize(frame, (640, 480))
                panels.append(frame)
            if not any_ok:
                break
            combined = np.hstack(panels)
            cv2.putText(combined, f"REPLAY {episode_dir.name}  (q/space to stop)",
                        (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow(window, combined)
            if (cv2.waitKey(delay_ms) & 0xFF) in (ord("q"), 27, ord(" ")):
                break
    finally:
        for c in caps:
            if c is not None:
                c.release()


def render_review_panel(episodes: list[dict], index: int, record_root: Path | None,
                        confirm_delete: str | None, width: int = 1280) -> np.ndarray:
    s, f, u = count_deploy_outcomes(record_root)
    n = len(episodes)
    visible = 12
    start = 0 if n <= visible else max(0, min(index - visible // 2, n - visible))
    end = min(n, start + visible)
    row_h, top = 28, 70
    height = top + max(1, end - start) * row_h + 24
    img = np.full((height, width, 3), 28, dtype=np.uint8)
    cv2.rectangle(img, (0, 0), (width, 3), (120, 150, 230), -1)
    cv2.putText(img, "REVIEW MODE", (20, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (230, 200, 120), 2, cv2.LINE_AA)
    cv2.putText(img, f"success {s}   fail {f}   unlabeled {u}   ({index + 1 if n else 0}/{n})",
                (230, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 205), 1, cv2.LINE_AA)
    cv2.putText(img, "up/down move | t success | f fail | d delete(x2) | space replay video | v/Esc exit",
                (20, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 152, 162), 1, cv2.LINE_AA)
    if n == 0:
        cv2.putText(img, "no rollout episodes in this folder", (20, top + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (120, 130, 210), 1, cv2.LINE_AA)
        return img
    for i in range(start, end):
        ep = episodes[i]
        y = top + (i - start) * row_h + 20
        sel = i == index
        if sel:
            cv2.rectangle(img, (12, y - 20), (width - 12, y + 6), (44, 48, 60), -1)
        lab = ep["label"]
        col = (96, 216, 132) if lab == "success" else (100, 100, 238) if lab == "failure" else (170, 174, 184)
        tag = lab
        if confirm_delete == ep["name"]:
            tag = "press d again to DELETE"
            col = (0, 140, 255)
        cv2.putText(img, ("> " if sel else "  ") + ep["name"], (20, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 235) if sel else (180, 180, 185), 1, cv2.LINE_AA)
        cv2.putText(img, tag, (width - 300, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2 if sel else 1, cv2.LINE_AA)
    return img


# Full (unmasked) arrow keycodes; values differ by OpenCV GUI backend (GTK / Qt).
_ARROW_UP = (65362, 16777235)
_ARROW_DOWN = (65364, 16777237)


def run_review_mode(record_root: Path | None, window: str = "FANUC policy client") -> None:
    """Modal review of past rollouts: navigate, relabel success/fail, delete, replay video."""
    if record_root is None:
        print("[review] no --record-root; nothing to review")
        return
    index = 0
    confirm_delete: str | None = None
    while True:
        episodes = list_deploy_episodes(record_root)
        n = len(episodes)
        index = max(0, min(index, n - 1)) if n else 0
        cv2.imshow(window, render_review_panel(episodes, index, record_root, confirm_delete))
        key_ex = cv2.waitKeyEx(200)
        if key_ex == -1:
            continue
        key = key_ex & 0xFF
        if key in (ord("v"), 27):
            break
        if n == 0:
            confirm_delete = None
            continue
        if key == ord("j") or key_ex in _ARROW_DOWN:
            index = min(n - 1, index + 1)
            confirm_delete = None
        elif key == ord("k") or key_ex in _ARROW_UP:
            index = max(0, index - 1)
            confirm_delete = None
        elif key in (ord("t"), ord("f")):
            ep = episodes[index]
            succeeded = key == ord("t")
            try:
                save_deploy_outcome(ep["dir"], succeeded)
                rename_deploy_episode(ep["dir"], succeeded)
            except Exception as error:  # noqa: BLE001
                print(f"[review] relabel failed: {error}")
            confirm_delete = None
        elif key == ord("d"):
            ep = episodes[index]
            if confirm_delete == ep["name"]:
                try:
                    discard_deploy_episode(ep["dir"])
                except Exception as error:  # noqa: BLE001
                    print(f"[review] delete failed: {error}")
                confirm_delete = None
                index = max(0, index - 1)
            else:
                confirm_delete = ep["name"]
        elif key in (ord(" "), ord("p"), ord("g")):
            play_episode_video(episodes[index]["dir"], window)
            confirm_delete = None


def stop_rollout_and_request_outcome(
    *,
    recorder: RealSenseEpisodeRecorder,
    robot_logger: DeployRobotLogger,
) -> tuple[Path | None, str]:
    episode_dir = stop_deploy_recording(recorder, robot_logger)
    if episode_dir is None:
        return None, "ROLLOUT STOPPED"
    force_summary = summarize_deploy_force(episode_dir)
    return (
        episode_dir,
        f"STOPPED: {force_summary}; press t=success, f=failure, d=discard",
    )


def capture_d435_picture_at_anchor(
    recorder: RealSenseEpisodeRecorder,
    episode_dir: Path,
    *,
    settle_s: float = 0.25,
    capture_subdir: str = "picture_anchor",
    image_name: str = "d435_picture.png",
    metadata_name: str = "d435_picture_metadata.json",
    capture_label: str = "picture_anchor",
) -> Path:
    deadline = time.perf_counter() + max(0.0, settle_s)
    while time.perf_counter() < deadline:
        recorder.poll_cameras()
        time.sleep(0.02)

    external_bgr, _wrist_bgr = recorder.latest_images()
    if external_bgr is None:
        raise RuntimeError("no D435/external frame available")

    capture_dir = episode_dir / capture_subdir
    capture_dir.mkdir(parents=True, exist_ok=True)
    image_path = capture_dir / image_name
    if not cv2.imwrite(str(image_path), external_bgr):
        raise RuntimeError(f"failed to write {image_path}")

    metadata_path = capture_dir / metadata_name
    metadata = {
        "image": image_path.name,
        "camera": "external",
        "model": "D435",
        "capture_label": capture_label,
        "t_capture_wall_ns": time.time_ns(),
        "t_capture_perf_ns": time.perf_counter_ns(),
    }
    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    return image_path


def maybe_capture_anchor_picture(
    *,
    recorder: RealSenseEpisodeRecorder,
    episode_dir: Path | None,
    enabled: bool,
) -> str:
    if not enabled:
        return ""
    if episode_dir is None:
        return "; no episode dir for anchor picture"
    try:
        image_path = capture_d435_picture_at_anchor(
            recorder,
            episode_dir,
            capture_subdir="anchor_return",
            image_name="d435_anchor.png",
            metadata_name="d435_anchor_metadata.json",
            capture_label="anchor_return",
        )
    except Exception as error:
        return f"; D435 anchor picture failed: {error}"
    return f"; D435 anchor picture saved: {image_path}"


def sleep_with_optional_preview(
    duration_s: float,
    recorder: RealSenseEpisodeRecorder | None = None,
    status: str = "",
    counts_text: str = "",
) -> int | None:
    if recorder is None:
        time.sleep(duration_s)
        return None

    deadline = time.perf_counter() + duration_s
    while time.perf_counter() < deadline:
        cv2.imshow("FANUC policy client", overlay_status(recorder.preview(), status, counts_text))
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("p"), ord("r"), ord("q"), 27):
            return key
        time.sleep(min(0.005, max(0.0, deadline - time.perf_counter())))
    return None


def over_force_limit(robot: RobotState, args: argparse.Namespace) -> str | None:
    """Return a FORCE_LIMIT status if the raw force magnitude |F| exceeds
    --force-limit-n, else None. Uses raw Fx/Fy/Fz (same quantity as the hardware
    force limit)."""
    limit = float(getattr(args, "force_limit_n", 0.0) or 0.0)
    if limit <= 0.0:
        return None
    mag = math.sqrt(robot.fx * robot.fx + robot.fy * robot.fy + robot.fz * robot.fz)
    if mag > limit:
        return f"FORCE_LIMIT: |F|={mag:.1f}N > {limit:.0f}N"
    return None


def execute_actions(
    *,
    actions: np.ndarray,
    recv_sock: socket.socket,
    send_sock: socket.socket,
    controller: FANUCController,
    robot: RobotState,
    args: argparse.Namespace,
    robot_logger: DeployRobotLogger | None = None,
    preview_recorder: RealSenseEpisodeRecorder | None = None,
    preview_status: str = "",
    counts_text: str = "",
    force_buf: deque[np.ndarray] | None = None,
    wire_compensator: WireForceCompensator | None = None,
    allow_r_interrupt: bool = True,
    obs_buf: deque | None = None,
    check_force: bool = False,
) -> tuple[RobotState | None, str]:
    dt = 1.0 / float(args.control_hz)
    current_robot: RobotState | None = robot
    prev_target: np.ndarray | None = None
    for i, action in enumerate(actions):
        grip_error = gripper_rollout_error(args) if check_force else None
        if grip_error is not None:
            return current_robot, grip_error
        current_robot = latest_robot_state(
            recv_sock,
            args.yaw_deg,
            current_robot,
            force_buf=force_buf,
            wire_compensator=wire_compensator,
        )
        if current_robot is None:
            return None, "LOST ROBOT STATE"
        over = over_force_limit(current_robot, args) if check_force else None
        if over is not None:
            return current_robot, over
        if robot_logger is not None:
            robot_logger.log(current_robot)
        if i > 0:  # i==0 obs was already snapshotted at predict time
            snapshot_obs(obs_buf, preview_recorder, current_robot, getattr(args, "gripper", None))
        if prev_target is None:
            # interpolate the first waypoint from the actual current pose
            prev_target = np.concatenate(
                [np.asarray([current_robot.x, current_robot.y, current_robot.z], dtype=np.float32),
                 yaw_to_rot(current_robot.yaw_deg)]
            )
        current_robot, args.yaw_deg, key = send_waypoint(
            send_sock=send_sock,
            recv_sock=recv_sock,
            controller=controller,
            robot=current_robot,
            prev_target=prev_target,
            action=np.asarray(action, dtype=np.float32),
            args=args,
            force_buf=force_buf,
            wire_compensator=wire_compensator,
            preview_recorder=preview_recorder,
            preview_status=preview_status,
            counts_text=counts_text,
        )
        prev_target = np.asarray(action, dtype=np.float32)
        if key == ord("p"):
            return current_robot, "PICTURE_REQUESTED"
        if key == ord("r") and allow_r_interrupt:
            return current_robot, "INTERRUPTED: r pressed"
        if key in (ord("q"), 27):
            return current_robot, "QUIT REQUESTED"
    return current_robot, "ok"


def execute_delta_actions(
    *,
    raw_actions: np.ndarray,
    recv_sock: socket.socket,
    send_sock: socket.socket,
    controller: FANUCController,
    robot: RobotState,
    args: argparse.Namespace,
    robot_logger: DeployRobotLogger | None = None,
    preview_recorder: RealSenseEpisodeRecorder | None = None,
    preview_status: str = "",
    counts_text: str = "",
    force_buf: deque[np.ndarray] | None = None,
    wire_compensator: WireForceCompensator | None = None,
    allow_r_interrupt: bool = True,
    obs_buf: deque | None = None,
    check_force: bool = False,
) -> tuple[RobotState | None, str]:
    dt = 1.0 / float(args.control_hz)
    current_robot: RobotState | None = robot
    for i, raw_action in enumerate(np.asarray(raw_actions, dtype=np.float32)):
        grip_error = gripper_rollout_error(args) if check_force else None
        if grip_error is not None:
            return current_robot, grip_error
        current_robot = latest_robot_state(
            recv_sock,
            args.yaw_deg,
            current_robot,
            force_buf=force_buf,
            wire_compensator=wire_compensator,
        )
        if current_robot is None:
            return None, "LOST ROBOT STATE"
        over = over_force_limit(current_robot, args) if check_force else None
        if over is not None:
            return current_robot, over
        if robot_logger is not None:
            robot_logger.log(current_robot)
        if i > 0:  # i==0 obs was already snapshotted at predict time
            snapshot_obs(obs_buf, preview_recorder, current_robot, getattr(args, "gripper", None))

        try:
            action = actions_to_absolute(raw_action[None, :], current_robot, "delta")
        except ValueError as error:
            return current_robot, f"REJECTED: step {i}: {error}"
        ok, reason = validate_chunk(action, current_robot, args)
        if not ok:
            return current_robot, rejection_with_raw_action(reason.replace("step 0:", f"step {i}:"), raw_actions, "delta")

        prev_target = np.concatenate(
            [np.asarray([current_robot.x, current_robot.y, current_robot.z], dtype=np.float32),
             yaw_to_rot(current_robot.yaw_deg)]
        )
        current_robot, args.yaw_deg, key = send_waypoint(
            send_sock=send_sock,
            recv_sock=recv_sock,
            controller=controller,
            robot=current_robot,
            prev_target=prev_target,
            action=np.asarray(action[0], dtype=np.float32),
            args=args,
            force_buf=force_buf,
            wire_compensator=wire_compensator,
            preview_recorder=preview_recorder,
            preview_status=preview_status,
            counts_text=counts_text,
        )
        if key == ord("p"):
            return current_robot, "PICTURE_REQUESTED"
        if key == ord("r") and allow_r_interrupt:
            return current_robot, "INTERRUPTED: r pressed"
        if key in (ord("q"), 27):
            return current_robot, "QUIT REQUESTED"
    return current_robot, "ok"


def run_pipelined_rollout(
    *,
    policy: socket.socket,
    recorder: RealSenseEpisodeRecorder,
    recv_sock: socket.socket,
    send_sock: socket.socket,
    controller: FANUCController,
    robot: RobotState,
    args: argparse.Namespace,
    robot_logger: DeployRobotLogger,
    force_buf: deque[np.ndarray],
    obs_buf: deque,
    wire_compensator: WireForceCompensator | None,
    counts_text: str = "",
    allow_r_interrupt: bool = True,
) -> tuple[RobotState | None, str]:
    """Asynchronous receding-horizon rollout (real-time chunking).

    The executor streams one waypoint per control period without ever pausing;
    a background thread infers the next chunk from the freshest observation.
    When a new chunk arrives, the first `steps executed since its observation`
    actions are skipped (latency compensation) and execution switches to it.
    Runs until interrupted (r/p/q), a safety rejection, or an error.
    """
    dt = 1.0 / float(args.control_hz)
    result_box: dict = {}
    box_lock = threading.Lock()
    worker: threading.Thread | None = None

    def infer_async(state_history: list, image_history: list, force_window: np.ndarray, rtc: dict | None) -> None:
        request = {
            "type": "predict",
            "external_bgr": image_history[-1][0],
            "wrist_bgr": image_history[-1][1],
            "state": state_history[-1][2],
            "external_bgr_seq": [h[0] for h in image_history],
            "wrist_bgr_seq": [h[1] for h in image_history],
            "state_seq": [h[2] for h in state_history],
            "force_window": force_window,
        }
        if rtc is not None:
            request["rtc"] = rtc
        try:
            send_msg(policy, request)
            response = recv_msg(policy)
        except Exception as error:  # surfaced in the main loop
            response = {"ok": False, "error": repr(error)}
        with box_lock:
            result_box["response"] = response

    queue: list[np.ndarray] = []
    in_flight = False
    adopted_id = None        # RTC: server chunk_id of the chunk being executed
    chunk_pos = 0            # RTC: index (in that chunk) of the next waypoint to execute
    steps_since_obs = 0      # executed waypoints since the in-flight/last obs
    steps_since_replan = 10**9   # force an immediate first inference
    prev_target: np.ndarray | None = None
    current: RobotState | None = robot
    try:
        while True:
            grip_error = gripper_rollout_error(args)
            if grip_error is not None:
                return current, grip_error
            # -- step boundary: fresh state, log, obs snapshot
            current = latest_robot_state(
                recv_sock, args.yaw_deg, current, force_buf=force_buf, wire_compensator=wire_compensator
            )
            if current is None:
                return None, "LOST ROBOT STATE"
            over = over_force_limit(current, args)
            if over is not None:
                return current, over
            robot_logger.log(current)
            snapshot_obs(obs_buf, recorder, current, getattr(args, "gripper", None))

            # -- harvest a finished inference, if any
            response = None
            with box_lock:
                if "response" in result_box:
                    response = result_box.pop("response")
            if response is not None:
                in_flight = False
                if not isinstance(response, dict) or not response.get("ok"):
                    error_text = response.get("error") if isinstance(response, dict) else repr(response)
                    return current, f"POLICY ERROR: {error_text}"
                actions = np.asarray(response["actions"], dtype=np.float32)
                offset = int(steps_since_obs)  # latency compensation
                if offset < len(actions):
                    queue = [a for a in actions[offset:]]
                    adopted_id, chunk_pos = response.get("chunk_id"), offset
                    if args.rtc and offset > args.rtc_delay_steps:
                        print(f"[rtc] inference took {offset} steps > --rtc-delay-steps {args.rtc_delay_steps}: "
                              "switching outside the continued part", flush=True)
                # else: prediction fully stale; keep executing the old queue

            # -- launch a new inference when due (single in-flight)
            if not in_flight and steps_since_replan >= max(1, int(args.replan_steps)):
                state_history = padded_observation_history(obs_buf, args.n_obs_steps, args.history_padding)
                image_history = padded_observation_history(obs_buf, args.n_image_obs_steps, args.history_padding)
                if state_history and image_history:
                    in_flight = True
                    steps_since_obs = 0
                    steps_since_replan = 0
                    rtc = None
                    if args.rtc and adopted_id is not None and queue:
                        rtc = {"chunk_id": adopted_id, "start": int(chunk_pos), "delay": int(args.rtc_delay_steps)}
                    worker = threading.Thread(
                        target=infer_async,
                        args=(state_history, image_history, make_force_window(force_buf), rtc),
                        daemon=True,
                    )
                    worker.start()

            # -- no chunk yet (only at rollout start): hold and wait
            if not queue:
                key = sleep_with_optional_preview(dt, recorder, "PIPELINE: waiting first chunk", counts_text)
                if key == ord("p"):
                    return current, "PICTURE_REQUESTED"
                if key == ord("r") and allow_r_interrupt:
                    return current, "INTERRUPTED: r pressed"
                if key in (ord("q"), 27):
                    return current, "QUIT REQUESTED"
                continue

            # -- execute the next waypoint (streamed at --stream-hz if enabled)
            raw_action = queue.pop(0)
            try:
                abs_action = actions_to_absolute(raw_action[None, :], current, args.action_mode)[0]
            except ValueError as error:
                return current, f"REJECTED: {error}"
            ok, reason = validate_chunk(abs_action[None, :], current, args)
            if not ok:
                return current, f"REJECTED: pipeline {reason}"
            if prev_target is None:
                prev_target = np.concatenate(
                    [np.asarray([current.x, current.y, current.z], dtype=np.float32),
                     yaw_to_rot(current.yaw_deg)]
                )
            current, args.yaw_deg, key = send_waypoint(
                send_sock=send_sock,
                recv_sock=recv_sock,
                controller=controller,
                robot=current,
                prev_target=prev_target,
                action=abs_action,
                args=args,
                force_buf=force_buf,
                wire_compensator=wire_compensator,
                preview_recorder=recorder,
                preview_status=f"PIPELINE: executing (queue {len(queue)})",
                counts_text=counts_text,
            )
            prev_target = abs_action
            steps_since_obs += 1
            chunk_pos += 1
            steps_since_replan += 1
            if key == ord("p"):
                return current, "PICTURE_REQUESTED"
            if key == ord("r") and allow_r_interrupt:
                return current, "INTERRUPTED: r pressed"
            if key in (ord("q"), 27):
                return current, "QUIT REQUESTED"
    finally:
        # drain an in-flight recv so the shared policy socket stays clean
        if worker is not None and worker.is_alive():
            worker.join(timeout=3.0)


def stop_recording_move_picture_and_capture(
    *,
    recorder: RealSenseEpisodeRecorder,
    robot_logger: DeployRobotLogger,
    robot: RobotState | None,
    picture_anchor: AnchorPose | None,
    recv_sock: socket.socket,
    send_sock: socket.socket,
    controller: FANUCController,
    args: argparse.Namespace,
    force_buf: deque[np.ndarray],
    wire_compensator: WireForceCompensator | None,
) -> tuple[RobotState | None, Path | None, str]:
    episode_dir, stop_status = stop_rollout_and_request_outcome(
        recorder=recorder,
        robot_logger=robot_logger,
    )
    if picture_anchor is None:
        return robot, episode_dir, f"{stop_status}; no picture anchor"
    if robot is None:
        return robot, episode_dir, f"{stop_status}; no robot state for picture anchor"

    actions = build_anchor_return_actions(robot, picture_anchor, args.return_step_m)
    ok, reason = validate_chunk(actions, robot, args)
    if not ok:
        return robot, episode_dir, f"{stop_status}; PICTURE ANCHOR REJECTED: {reason}"

    print(f"{stop_status}; moving to picture anchor ({len(actions)} steps)")
    robot, result = execute_actions(
        actions=actions,
        recv_sock=recv_sock,
        send_sock=send_sock,
        controller=controller,
        robot=robot,
        args=args,
        robot_logger=robot_logger,
        preview_recorder=recorder,
        preview_status=f"{stop_status}; moving to picture anchor",
        force_buf=force_buf,
        wire_compensator=wire_compensator,
    )
    if robot is None:
        return robot, episode_dir, f"{stop_status}; picture anchor move ended: {result}"

    if episode_dir is None:
        return robot, episode_dir, "AT PICTURE ANCHOR: no active recording to save picture"

    try:
        image_path = capture_d435_picture_at_anchor(recorder, episode_dir)
    except Exception as error:
        return robot, episode_dir, f"{stop_status}; D435 picture failed: {error}; press t/f/d"
    return robot, episode_dir, f"{stop_status}; D435 picture saved: {image_path}; press t/f/d"


_COUNT_RE = re.compile(r"(success|fail|unlabeled)\s*=\s*(\d+)", re.IGNORECASE)
_DEPLOY_KEYS_HINT = "Space start | o/c gripper | r stop | t/f label | d discard | v review | p picture | q quit"


def overlay_status(preview: np.ndarray, status: str, counts_text: str = "") -> np.ndarray:
    """Collection-UI-style status panel: status pill row, colored success/fail/
    unlabeled counts, and a key hint line, below the camera preview."""
    image = preview.copy()
    w = image.shape[1]
    counts = {k.lower(): int(v) for k, v in _COUNT_RE.findall(counts_text or "")}
    panel_h = 96
    panel = np.full((panel_h, w, 3), 26, dtype=np.uint8)
    cv2.rectangle(panel, (0, 0), (w, 3), (66, 176, 80), -1)

    # row 1: status pill
    F = cv2.FONT_HERSHEY_SIMPLEX
    (tw, _), _ = cv2.getTextSize(status, F, 0.62, 2)
    pill_w = min(w - 28, tw + 24)
    cv2.rectangle(panel, (14, 12), (14 + pill_w, 40), (44, 100, 60), -1)
    cv2.putText(panel, status[:120], (24, 32), F, 0.62, (235, 235, 235), 2, cv2.LINE_AA)

    # row 2: colored counts
    def stat(x, label, value, color):
        cv2.putText(panel, label, (x, 66), F, 0.55, (150, 152, 162), 1, cv2.LINE_AA)
        x += cv2.getTextSize(label + " ", F, 0.55, 1)[0][0]
        cv2.putText(panel, str(value), (x, 66), F, 0.6, color, 2, cv2.LINE_AA)
        return x + cv2.getTextSize(str(value), F, 0.6, 2)[0][0] + 26

    cx = 16
    cx = stat(cx, "success", counts.get("success", 0), (96, 216, 132))
    cx = stat(cx, "fail", counts.get("fail", 0), (100, 100, 238))
    if counts.get("unlabeled"):
        cx = stat(cx, "unlabeled", counts["unlabeled"], (170, 174, 184))
    total = counts.get("success", 0) + counts.get("fail", 0) + counts.get("unlabeled", 0)
    stat(cx, "total", total, (210, 214, 220))

    # row 3: key hints
    cv2.putText(panel, _DEPLOY_KEYS_HINT, (16, 88), F, 0.46, (126, 129, 141), 1, cv2.LINE_AA)
    return np.vstack([image, panel])


def wait_for_fresh_camera_images(
    recorder: RealSenseEpisodeRecorder,
    previous_indices: tuple[int, int] | None,
    timeout_s: float,
    *,
    status: str = "WAITING FOR NEW CAMERA FRAME",
    counts_text: str = "",
) -> tuple[np.ndarray | None, np.ndarray | None, tuple[int, int] | None, str]:
    deadline = time.perf_counter() + max(0.0, float(timeout_s))
    last_indices: tuple[int, int] | None = None
    while True:
        recorder.poll_cameras()
        indices = recorder.latest_frame_indices()
        external_bgr, wrist_bgr = recorder.latest_images()
        last_indices = indices
        has_images = external_bgr is not None and wrist_bgr is not None
        if previous_indices is None:
            fresh = indices[0] > 0 and indices[1] > 0
        else:
            fresh = indices[0] > previous_indices[0] and indices[1] > previous_indices[1]
        if has_images and fresh:
            return external_bgr, wrist_bgr, indices, "fresh"

        cv2.imshow("FANUC policy client", overlay_status(recorder.preview(), status, counts_text))
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            return None, None, previous_indices, "QUIT REQUESTED"
        if time.perf_counter() >= deadline:
            if previous_indices is None:
                reason = f"NO FRESH CAMERA FRAME: indices={indices}"
            else:
                reason = (
                    "NO FRESH CAMERA FRAME: "
                    f"prev external/wrist={previous_indices}, current external/wrist={indices}"
                )
            return None, None, last_indices, reason
        time.sleep(0.002)


def predict_and_execute_chunk(
    *,
    policy: socket.socket,
    recorder: RealSenseEpisodeRecorder,
    recv_sock: socket.socket,
    send_sock: socket.socket,
    controller: FANUCController,
    robot: RobotState,
    args: argparse.Namespace,
    robot_logger: DeployRobotLogger,
    force_buf: deque[np.ndarray],
    last_camera_indices: tuple[int, int] | None,
    counts_text: str = "",
    wire_compensator: WireForceCompensator | None = None,
    allow_r_interrupt: bool = True,
    obs_buf: deque | None = None,
) -> tuple[RobotState | None, str, bool, tuple[int, int] | None]:
    grip_error = gripper_rollout_error(args)
    if grip_error is not None:
        return robot, grip_error, False, last_camera_indices
    external_bgr, wrist_bgr, camera_indices, frame_status = wait_for_fresh_camera_images(
        recorder,
        last_camera_indices,
        args.fresh_frame_timeout_s,
        status="WAITING FOR NEW CAMERA FRAME",
        counts_text=counts_text,
    )
    if frame_status == "QUIT REQUESTED":
        return robot, frame_status, False, last_camera_indices
    if external_bgr is None or wrist_bgr is None or camera_indices is None:
        return robot, frame_status, False, last_camera_indices
    grip_error = gripper_rollout_error(args)
    if grip_error is not None:
        return robot, grip_error, False, camera_indices

    # Re-read the robot state AFTER the fresh-frame wait so the state matches
    # the image timestamp (training obs pairs are time-aligned).
    refreshed = latest_robot_state(
        recv_sock, args.yaw_deg, robot, force_buf=force_buf, wire_compensator=wire_compensator
    )
    if refreshed is not None:
        robot = refreshed

    now = time.perf_counter()
    if obs_buf is not None:
        obs_buf.append((external_bgr, wrist_bgr, make_policy_state(robot, getattr(args, "gripper", None)), now))
        state_history = padded_observation_history(obs_buf, args.n_obs_steps, args.history_padding)
        image_history = padded_observation_history(obs_buf, args.n_image_obs_steps, args.history_padding)
    else:
        current_obs = (external_bgr, wrist_bgr, make_policy_state(robot, getattr(args, "gripper", None)), now)
        state_history = padded_observation_history([current_obs], args.n_obs_steps, args.history_padding)
        image_history = padded_observation_history([current_obs], args.n_image_obs_steps, args.history_padding)

    request = {
        "type": "predict",
        # legacy single-obs keys (backward compatible with an older server)
        "external_bgr": external_bgr,
        "wrist_bgr": wrist_bgr,
        "state": state_history[-1][2],
        # Separate histories avoid duplicating full-resolution images when a
        # policy uses a long state history but only a few camera frames.
        "external_bgr_seq": [h[0] for h in image_history],
        "wrist_bgr_seq": [h[1] for h in image_history],
        "state_seq": [h[2] for h in state_history],
        "force_window": make_force_window(force_buf),
    }
    send_msg(policy, request)
    response = recv_msg(policy)
    if not isinstance(response, dict) or not response.get("ok"):
        error_text = response.get("error") if isinstance(response, dict) else repr(response)
        return robot, f"POLICY ERROR: {error_text}", False, camera_indices

    model_n_obs = response.get("n_state_obs_steps", response.get("n_obs_steps"))
    if model_n_obs is not None and int(model_n_obs) != int(args.n_obs_steps) and not getattr(args, "_nobs_warned", False):
        args._nobs_warned = True
        print(
            f"WARNING: checkpoint expects n_obs_steps={int(model_n_obs)} but --n-obs-steps={int(args.n_obs_steps)}; "
            "the runtime pads/trims from the sent history, so this still runs, but pass the matching flag "
            "(or use run-policy-client.sh) to keep the history semantics intended."
        )
    model_n_image_obs = response.get("n_image_obs_steps")
    if (
        model_n_image_obs is not None
        and int(model_n_image_obs) != int(args.n_image_obs_steps)
        and not getattr(args, "_nimage_warned", False)
    ):
        args._nimage_warned = True
        print(
            f"WARNING: checkpoint expects n_image_obs_steps={int(model_n_image_obs)} but "
            f"--n-image-obs-steps={int(args.n_image_obs_steps)}; use run-policy-client.sh "
            "to read the matching value from the config."
        )

    raw_actions = np.asarray(response["actions"], dtype=np.float32)[: args.exec_steps]
    print(f"EXECUTING {len(raw_actions)} steps, policy {response.get('latency_ms', 0.0):.1f} ms")
    if args.action_mode == "delta":
        next_robot, result = execute_delta_actions(
            raw_actions=raw_actions,
            recv_sock=recv_sock,
            send_sock=send_sock,
            controller=controller,
            robot=robot,
            args=args,
            robot_logger=robot_logger,
            preview_recorder=recorder,
            preview_status=f"EXECUTING {len(raw_actions)} policy steps",
            counts_text=counts_text,
            force_buf=force_buf,
            wire_compensator=wire_compensator,
            allow_r_interrupt=allow_r_interrupt,
            obs_buf=obs_buf,
            check_force=True,
        )
        if isinstance(result, str) and (
            result.startswith("REJECTED:")
            or result.startswith("GRIPPER ERROR:")
            or result.startswith("INTERRUPTED:")
            or result.startswith("FORCE_LIMIT")
            or result == "PICTURE_REQUESTED"
            or result == "QUIT REQUESTED"
        ):
            return next_robot, result, False, camera_indices
    else:
        actions = actions_to_absolute(raw_actions, robot, args.action_mode)
        ok, reason = validate_chunk(actions, robot, args)
        if not ok:
            return robot, rejection_with_raw_action(reason, raw_actions, args.action_mode), False, camera_indices
        next_robot, result = execute_actions(
            actions=actions,
            recv_sock=recv_sock,
            send_sock=send_sock,
            controller=controller,
            robot=robot,
            args=args,
            robot_logger=robot_logger,
            preview_recorder=recorder,
            preview_status=f"EXECUTING {len(actions)} policy steps",
            counts_text=counts_text,
            force_buf=force_buf,
            wire_compensator=wire_compensator,
            allow_r_interrupt=allow_r_interrupt,
            obs_buf=obs_buf,
            check_force=True,
        )
        if isinstance(result, str) and (
            result.startswith("INTERRUPTED:")
            or result.startswith("GRIPPER ERROR:")
            or result.startswith("FORCE_LIMIT")
            or result == "PICTURE_REQUESTED"
            or result == "QUIT REQUESTED"
        ):
            return next_robot, result, False, camera_indices
    return next_robot, f"DONE: {result}", True, camera_indices


def main() -> None:
    global ROTATION_ENCODING
    args = parse_args()
    ROTATION_ENCODING = str(args.rotation_encoding)
    # exec_steps just selects how many of the predicted chunk to execute before
    # replanning (response["actions"][:exec_steps]); the cap only needs to cover
    # the model's chunk size (e.g. chunk48). Slicing safely takes all if it
    # exceeds the returned chunk.
    if args.exec_steps < 1 or args.exec_steps > 64:
        raise ValueError("--exec-steps must be in [1, 64]")
    if args.rtc and not args.pipeline:
        raise ValueError("--rtc needs --pipeline (asynchronous execution)")
    if args.rtc_delay_steps < 1:
        raise ValueError("--rtc-delay-steps must be >= 1")
    if args.n_obs_steps < 1 or args.n_image_obs_steps < 1:
        raise ValueError("observation history lengths must be positive")
    anchor = load_anchor(args.anchor)
    picture_anchor = load_picture_anchor(args.anchor, args.picture_anchor)
    args.yaw_deg = float(anchor.yaw_deg)
    if args.lock_yaw is not None:
        # Keep reported/logged yaw consistent with the fixed command from step 0.
        args.yaw_deg = wrap_yaw_deg(float(args.lock_yaw))
    needs_startup_anchor_return = True
    wire_compensator = (
        WireForceCompensator.from_json(args.wire_force_compensation_json)
        if args.wire_force_compensation_json is not None
        else None
    )
    gripper = GripperKeyController(args.initial_gripper_state)
    policy = socket.create_connection((args.policy_host, args.policy_port), timeout=10.0)
    try:
        send_msg(policy, {"type": "info"})
        configure_policy_client(args, recv_msg(policy), gripper)
    except Exception:
        policy.close()
        raise
    force_buf: deque[np.ndarray] = deque(maxlen=FORCE_WINDOW)
    obs_buf: deque[tuple[np.ndarray, np.ndarray, np.ndarray, float]] = deque(
        maxlen=max(int(args.n_obs_steps), int(args.n_image_obs_steps))
    )

    replay_rows: list[dict[str, float]] | None = None
    if args.replay_episode is not None:
        replay_rows = load_replay_rows(args.replay_episode.expanduser().resolve())
        dur = (replay_rows[-1]["t_perf_ns"] - replay_rows[0]["t_perf_ns"]) / 1e9
        print(f"Replay prefix loaded: {args.replay_episode} "
              f"({len(replay_rows)} rows, {dur:.1f}s at x{args.replay_speed:g})")
        print("  Space starts the REPLAY; press Space again mid-replay to hand over to the policy.")

    from recording.episode_recorder import RealSenseEpisodeRecorder

    controller = FANUCController()
    recorder = RealSenseEpisodeRecorder(
        REPO_ROOT / "dataset",
        external_serial=args.external_serial,
        wrist_serial=args.wrist_serial,
    )
    recorder.start_background_polling()

    recv_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    recv_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    recv_sock.bind((LOCAL_IP, LOCAL_RECV_PORT))
    recv_sock.setblocking(False)

    send_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    send_sock.bind((LOCAL_IP, LOCAL_SEND_PORT))

    status = "WAITING: will return to anchor before enabling Space"
    robot: RobotState | None = None
    robot_logger = DeployRobotLogger()
    rollout_running = False
    pending_outcome_episode: Path | None = None
    counts_text = format_deploy_counts(args.record_root)
    next_counts_refresh = 0.0
    last_policy_camera_indices: tuple[int, int] | None = None

    print("Manual policy chunk runner ready.")
    print("Do not run run-robot-controller.sh at the same time.")
    print(f"Anchor: x={anchor.x:.4f}, y={anchor.y:.4f}, z={anchor.z:.4f}, yaw={anchor.yaw_deg:.2f} deg")
    if picture_anchor is None:
        print("Picture anchor: not found")
    else:
        print(
            f"Picture anchor: x={picture_anchor.x:.4f}, y={picture_anchor.y:.4f}, "
            f"z={picture_anchor.z:.4f}, yaw={picture_anchor.yaw_deg:.2f} deg"
        )
    print(f"Action mode: {args.action_mode}")
    print(
        f"Rotation encoding: {ROTATION_ENCODING} "
        f"(actions {args.policy_action_dim}D, state {5 + rotation_dim()}D)"
    )
    print(f"Observation history: state={args.n_obs_steps}, images={args.n_image_obs_steps}, padding={args.history_padding}")
    if args.gripper is not None:
        print(f"Policy gripper: enabled; initial commanded state={gripper.state} (0=open, 1=closed)")
        if gripper.state is None:
            print("Set the gripper with o/c before Space, or declare --initial-gripper-state open/closed at launch.")
    print(f"Space mode: {args.space_mode}")
    if float(getattr(args, "stream_hz", 0.0) or 0.0) > float(args.control_hz):
        print(f"Waypoint streaming: interpolated sub-targets at {float(args.stream_hz):.0f} Hz "
              f"({int(round(float(args.stream_hz) / float(args.control_hz)))} per control step)")
    else:
        print("Waypoint streaming: OFF (one sparse target per control step; robot will step-and-settle)")
    if args.lock_yaw is not None:
        print(f"Yaw LOCKED: policy yaw ignored, commanding fixed {wrap_yaw_deg(float(args.lock_yaw)):.2f} deg")
    if args.wire_force_compensation_json is not None:
        print(f"Wire force compensation: {args.wire_force_compensation_json.expanduser().resolve()}")
    else:
        print("Wire force compensation: disabled; policy force input uses raw Fx/Fy/Fz")
    if args.record_root is not None:
        print(f"Deployment recordings: {args.record_root.expanduser().resolve()}")
    if args.picture:
        print("Anchor picture capture: enabled (save D435 image after normal anchor return)")
    if picture_anchor is None:
        print("Keys: Space=start rollout, o=open gripper, c=close gripper, r=stop+return anchor, t=success, f=failure, d=discard, "
              "v=review past rollouts (relabel/delete/replay video), q/Esc=quit")
    else:
        print(
            "Keys: Space=start rollout, o=open gripper, c=close gripper, p=end/save+picture, r=return anchor only when idle, "
            "t=success, f=failure, d=discard, "
            "v=review past rollouts (relabel/delete/replay video), q/Esc=quit"
        )

    try:
        while True:
            robot = latest_robot_state(
                recv_sock,
                args.yaw_deg,
                robot,
                force_buf=force_buf,
                wire_compensator=wire_compensator,
            )
            robot_logger.log(robot)
            now = time.perf_counter()
            if now >= next_counts_refresh:
                counts_text = format_deploy_counts(args.record_root)
                next_counts_refresh = now + 1.0
            if robot is None:
                status = "WAITING FOR RTOS STATE"
            elif time.perf_counter() - robot.received_perf > 0.5:
                status = "RTOS STATE STALE"
            elif needs_startup_anchor_return:
                actions = build_anchor_return_actions(robot, anchor, args.return_step_m)
                ok, reason = validate_chunk(actions, robot, args)
                if not ok:
                    status = f"ANCHOR RETURN REJECTED: {reason}"
                    print(status)
                    needs_startup_anchor_return = False
                else:
                    status = f"RETURNING TO ANCHOR ({len(actions)} steps)"
                    print(status)
                    cv2.imshow("FANUC policy client", overlay_status(recorder.preview(), status, counts_text))
                    cv2.waitKey(1)
                    robot, result = execute_actions(
                        actions=actions,
                        recv_sock=recv_sock,
                        send_sock=send_sock,
                        controller=controller,
                        robot=robot,
                        args=args,
                        robot_logger=robot_logger,
                        force_buf=force_buf,
                        wire_compensator=wire_compensator,
                    )
                    needs_startup_anchor_return = False
                    status = "READY: Space=execute chunk" if robot is not None else f"ANCHOR RETURN DONE: {result}"

            cv2.imshow("FANUC policy client", overlay_status(recorder.preview(), status, counts_text))
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            gripper_status = handle_gripper_key(key, gripper)
            if gripper_status is not None:
                status = gripper_status
                continue
            if pending_outcome_episode is not None:
                if key not in (ord("t"), ord("f"), ord("d")):
                    continue
                discarded = key == ord("d")
                saved_episode_dir: Path | None = None
                if discarded:
                    discarded_episode = pending_outcome_episode
                    discard_deploy_episode(discarded_episode)
                    print(f"Discarded deployment episode: {discarded_episode}")
                else:
                    succeeded = key == ord("t")
                    save_deploy_outcome(pending_outcome_episode, succeeded)
                    labeled_episode = rename_deploy_episode(pending_outcome_episode, succeeded)
                    saved_episode_dir = labeled_episode
                    print(f"Saved deployment outcome: {labeled_episode} -> {'success' if succeeded else 'failure'}")
                counts_text = format_deploy_counts(args.record_root)
                next_counts_refresh = time.perf_counter() + 1.0
                pending_outcome_episode = None
                if robot is None:
                    status = "DEPLOYMENT DISCARDED, NO ROBOT STATE: cannot return to anchor" if discarded else "OUTCOME SAVED, NO ROBOT STATE: cannot return to anchor"
                    continue
                actions = build_anchor_return_actions(robot, anchor, args.return_step_m)
                ok, reason = validate_chunk(actions, robot, args)
                if not ok:
                    status = f"ANCHOR RETURN REJECTED: {reason}"
                    print(status)
                    continue
                status = (
                    f"DEPLOYMENT DISCARDED, RETURNING TO ANCHOR ({len(actions)} steps)"
                    if discarded
                    else f"OUTCOME SAVED, RETURNING TO ANCHOR ({len(actions)} steps)"
                )
                print(status)
                robot, result = execute_actions(
                    actions=actions,
                    recv_sock=recv_sock,
                    send_sock=send_sock,
                    controller=controller,
                    robot=robot,
                    args=args,
                    robot_logger=robot_logger,
                    force_buf=force_buf,
                    wire_compensator=wire_compensator,
                )
                capture_note = maybe_capture_anchor_picture(
                    recorder=recorder,
                    episode_dir=saved_episode_dir,
                    enabled=args.picture and robot is not None and saved_episode_dir is not None,
                )
                status = (
                    f"READY: Space=execute chunk{capture_note}"
                    if robot is not None
                    else f"ANCHOR RETURN DONE: {result}"
                )
                continue
            if key == ord("v") and not rollout_running and not recorder.recording:
                # Review past rollouts: navigate, relabel success/fail, delete, replay video.
                run_review_mode(args.record_root)
                counts_text = format_deploy_counts(args.record_root)
                next_counts_refresh = time.perf_counter() + 1.0
                status = "READY: Space=execute chunk" if robot is not None else status
                continue
            if key == ord("p"):
                if picture_anchor is None:
                    status = "NO PICTURE ANCHOR: expected picture_anchor.json next to anchor.json"
                    print(status)
                    continue
                if rollout_running or recorder.recording:
                    rollout_running = False
                    robot, episode_dir, status = stop_recording_move_picture_and_capture(
                        recorder=recorder,
                        robot_logger=robot_logger,
                        robot=robot,
                        picture_anchor=picture_anchor,
                        recv_sock=recv_sock,
                        send_sock=send_sock,
                        controller=controller,
                        args=args,
                        force_buf=force_buf,
                        wire_compensator=wire_compensator,
                    )
                    print(status)
                    if episode_dir is not None:
                        pending_outcome_episode = episode_dir
                    continue
                if robot is None:
                    status = "NO ROBOT STATE: cannot move to picture anchor"
                    print(status)
                    continue
                actions = build_anchor_return_actions(robot, picture_anchor, args.return_step_m)
                ok, reason = validate_chunk(actions, robot, args)
                if not ok:
                    status = f"PICTURE ANCHOR REJECTED: {reason}"
                    print(status)
                    continue
                status = f"MOVING TO PICTURE ANCHOR ({len(actions)} steps)"
                print(status)
                robot, result = execute_actions(
                    actions=actions,
                    recv_sock=recv_sock,
                    send_sock=send_sock,
                    controller=controller,
                    robot=robot,
                    args=args,
                    robot_logger=robot_logger,
                    force_buf=force_buf,
                    wire_compensator=wire_compensator,
                )
                status = "AT PICTURE ANCHOR: press r to return start anchor" if robot is not None else f"PICTURE ANCHOR DONE: {result}"
                continue
            if key == ord("r"):
                if (rollout_running or recorder.recording) and picture_anchor is not None:
                    status = "USE p TO END/SAVE: picture-anchor deploy requires D435 picture"
                    print(status)
                    continue
                rollout_running = False
                episode_dir, status = stop_rollout_and_request_outcome(
                    recorder=recorder,
                    robot_logger=robot_logger,
                )
                if episode_dir is not None:
                    pending_outcome_episode = episode_dir
                    print(status)
                    continue
                if robot is None:
                    status = "NO ROBOT STATE: cannot return to anchor"
                    continue
                actions = build_anchor_return_actions(robot, anchor, args.return_step_m)
                ok, reason = validate_chunk(actions, robot, args)
                if not ok:
                    status = f"ANCHOR RETURN REJECTED: {reason}"
                    print(status)
                    continue
                status = f"RETURNING TO ANCHOR ({len(actions)} steps)"
                print(status)
                robot, result = execute_actions(
                    actions=actions,
                    recv_sock=recv_sock,
                    send_sock=send_sock,
                    controller=controller,
                    robot=robot,
                    args=args,
                    robot_logger=robot_logger,
                    force_buf=force_buf,
                    wire_compensator=wire_compensator,
                )
                status = "READY: Space=execute chunk" if robot is not None else f"ANCHOR RETURN DONE: {result}"
                continue
            if key == 32:
                grip_error = gripper_rollout_error(args)
                if grip_error is not None:
                    status = grip_error
                    print(status)
                    continue
                replay_takeover = False
                if replay_rows is not None and not rollout_running:
                    if robot is None:
                        status = "NO ROBOT STATE: cannot start replay"
                        print(status)
                        continue
                    print(f"REPLAYING {len(replay_rows)} recorded rows "
                          "(Space=policy takeover, r=abort, q=quit)")
                    obs_buf.clear()
                    robot, replay_status = run_replay_until_takeover(
                        rows=replay_rows,
                        recv_sock=recv_sock,
                        send_sock=send_sock,
                        controller=controller,
                        robot=robot,
                        args=args,
                        recorder=recorder,
                        obs_buf=obs_buf,
                        force_buf=force_buf,
                        wire_compensator=wire_compensator,
                        counts_text=counts_text,
                    )
                    print(f"Replay result: {replay_status}")
                    if replay_status == "QUIT REQUESTED":
                        break
                    if replay_status != "TAKEOVER":
                        status = f"{replay_status}: r=return anchor, Space=replay again"
                        continue
                    status = "POLICY TAKEOVER"
                    replay_takeover = True
                starting_new_episode = not recorder.recording
                if starting_new_episode and not replay_takeover:
                    obs_buf.clear()
                episode_dir = start_deploy_recording(recorder, robot_logger, args)
                robot_logger.log(robot)
                rollout_running = True
                last_policy_camera_indices = None
                if episode_dir is not None:
                    status = f"ROLLOUT STARTED, RECORDING {episode_dir.name}"
                    print(f"Recording deployment episode: {episode_dir}")
                else:
                    status = "ROLLOUT STARTED"
            elif not rollout_running:
                continue
            if robot is None:
                status = "NO ROBOT STATE: rollout paused"
                rollout_running = False
                continue

            if args.pipeline and args.space_mode == "continuous":
                status = "PIPELINED ROLLOUT (r=stop, p=picture, q=quit)"
                print(status)
                cv2.imshow("FANUC policy client", overlay_status(recorder.preview(), status, counts_text))
                cv2.waitKey(1)
                robot, status = run_pipelined_rollout(
                    policy=policy,
                    recorder=recorder,
                    recv_sock=recv_sock,
                    send_sock=send_sock,
                    controller=controller,
                    robot=robot,
                    args=args,
                    robot_logger=robot_logger,
                    force_buf=force_buf,
                    obs_buf=obs_buf,
                    wire_compensator=wire_compensator,
                    counts_text=counts_text,
                    allow_r_interrupt=picture_anchor is None,
                )
                print(status)
                rollout_running = False
                if status == "PICTURE_REQUESTED":
                    robot, episode_dir, status = stop_recording_move_picture_and_capture(
                        recorder=recorder,
                        robot_logger=robot_logger,
                        robot=robot,
                        picture_anchor=picture_anchor,
                        recv_sock=recv_sock,
                        send_sock=send_sock,
                        controller=controller,
                        args=args,
                        force_buf=force_buf,
                        wire_compensator=wire_compensator,
                    )
                    print(status)
                    if episode_dir is not None:
                        pending_outcome_episode = episode_dir
                    continue
                if status.startswith("FORCE_LIMIT"):
                    # Over-force: stop/save the rollout, then move back to the
                    # start anchor (force check disabled during the retreat, which
                    # lifts off contact and relieves the force).
                    episode_dir, _outcome_status = stop_rollout_and_request_outcome(
                        recorder=recorder,
                        robot_logger=robot_logger,
                    )
                    if episode_dir is not None:
                        pending_outcome_episode = episode_dir
                    if robot is not None:
                        ret_actions = build_anchor_return_actions(robot, anchor, args.return_step_m)
                        robot, _ = execute_actions(
                            actions=ret_actions,
                            recv_sock=recv_sock,
                            send_sock=send_sock,
                            controller=controller,
                            robot=robot,
                            args=args,
                            robot_logger=robot_logger,
                            force_buf=force_buf,
                            wire_compensator=wire_compensator,
                            allow_r_interrupt=False,
                            check_force=False,
                        )
                    status = f"{status} -> returned to anchor; press t/f, Space to resume"
                    print(status)
                    continue
                if status.startswith("INTERRUPTED:"):
                    episode_dir, status = stop_rollout_and_request_outcome(
                        recorder=recorder,
                        robot_logger=robot_logger,
                    )
                    if episode_dir is not None:
                        pending_outcome_episode = episode_dir
                        print(status)
                        continue
                if status == "QUIT REQUESTED":
                    break
                continue

            status = "PREDICTING..."
            cv2.imshow("FANUC policy client", overlay_status(recorder.preview(), status, counts_text))
            cv2.waitKey(1)
            chunk_result = predict_and_execute_chunk(
                policy=policy,
                recorder=recorder,
                recv_sock=recv_sock,
                send_sock=send_sock,
                controller=controller,
                robot=robot,
                args=args,
                robot_logger=robot_logger,
                force_buf=force_buf,
                last_camera_indices=last_policy_camera_indices,
                counts_text=counts_text,
                wire_compensator=wire_compensator,
                allow_r_interrupt=picture_anchor is None,
                obs_buf=obs_buf,
            )
            if len(chunk_result) == 3:
                robot, status, executed = chunk_result
            else:
                robot, status, executed, last_policy_camera_indices = chunk_result
            if not executed:
                print(status)
                rollout_running = False
                if status == "PICTURE_REQUESTED":
                    robot, episode_dir, status = stop_recording_move_picture_and_capture(
                        recorder=recorder,
                        robot_logger=robot_logger,
                        robot=robot,
                        picture_anchor=picture_anchor,
                        recv_sock=recv_sock,
                        send_sock=send_sock,
                        controller=controller,
                        args=args,
                        force_buf=force_buf,
                        wire_compensator=wire_compensator,
                    )
                    print(status)
                    if episode_dir is not None:
                        pending_outcome_episode = episode_dir
                    continue
                if status.startswith("FORCE_LIMIT"):
                    # Over-force: stop/save the rollout, then move back to the
                    # start anchor (force check disabled during the retreat, which
                    # lifts off contact and relieves the force).
                    episode_dir, _outcome_status = stop_rollout_and_request_outcome(
                        recorder=recorder,
                        robot_logger=robot_logger,
                    )
                    if episode_dir is not None:
                        pending_outcome_episode = episode_dir
                    if robot is not None:
                        ret_actions = build_anchor_return_actions(robot, anchor, args.return_step_m)
                        robot, _ = execute_actions(
                            actions=ret_actions,
                            recv_sock=recv_sock,
                            send_sock=send_sock,
                            controller=controller,
                            robot=robot,
                            args=args,
                            robot_logger=robot_logger,
                            force_buf=force_buf,
                            wire_compensator=wire_compensator,
                            allow_r_interrupt=False,
                            check_force=False,
                        )
                    status = f"{status} -> returned to anchor; press t/f, Space to resume"
                    print(status)
                    continue
                if status.startswith("INTERRUPTED:"):
                    episode_dir, status = stop_rollout_and_request_outcome(
                        recorder=recorder,
                        robot_logger=robot_logger,
                    )
                    if episode_dir is not None:
                        pending_outcome_episode = episode_dir
                        print(status)
                        continue
                if status == "QUIT REQUESTED":
                    break
            elif args.space_mode == "chunk":
                rollout_running = False
                status = f"{status}: Space=execute next chunk, r=return anchor"
            else:
                status = f"{status}: running, r=stop and return anchor"
    finally:
        stop_deploy_recording(recorder, robot_logger)
        try:
            send_msg(policy, {"type": "quit"})
        except Exception:
            pass
        policy.close()
        recorder.close()
        recv_sock.close()
        send_sock.close()


if __name__ == "__main__":
    main()
