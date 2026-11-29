#!/usr/bin/env python3
"""Standalone RealSense camera recorder controlled by local UDP commands."""
from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import socket
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from marker_detector.extract_whiteboard_circle import (
    crop_inset,
    draw_circle_score_overlay,
    extract_marker_mask,
    score_circle,
)
from marker_detector.extract_whiteboard_square import (
    draw_square_score_overlay,
    score_square,
)
from marker_detector.apriltag_rectify import (
    DEFAULT_BOARD_HEIGHT_CM,
    DEFAULT_BOARD_ORDER,
    DEFAULT_BOARD_WIDTH_CM,
    draw_apriltag_board_overlay,
    tag_board_corners_from_image,
    warp_tag_board,
)
from recording.episode_recorder import RealSenseEpisodeRecorder

try:
    from PIL import Image, ImageDraw, ImageFont
    _HAS_PIL = True
except Exception:  # pragma: no cover - fallback to OpenCV text if Pillow absent
    _HAS_PIL = False

# Crisp anti-aliased UI fonts (TrueType). Cached by (size, weight).
_FONT_PATHS = {
    "regular": [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
    ],
    "bold": [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
    ],
}
_font_cache: dict = {}


def _ui_font(size: int, *, bold: bool = False):
    key = (size, bold)
    if key not in _font_cache:
        font = None
        if _HAS_PIL:
            for path in _FONT_PATHS["bold" if bold else "regular"]:
                try:
                    font = ImageFont.truetype(path, size)
                    break
                except Exception:
                    continue
            if font is None:
                font = ImageFont.load_default()
        _font_cache[key] = font
    return _font_cache[key]


DEFAULT_DATASET_ROOT = Path(__file__).resolve().parents[1] / "dataset"
DEFAULT_ROBOT_HOST = "127.0.0.1"
DEFAULT_ROBOT_PORT = 9300
DRAW_TASKS = {"draw", "draw_circle", "draw_square"}


def normalize_task(task: str) -> str:
    task = task.strip().lower()
    return "draw_circle" if task == "draw" else task


def is_draw_task(task: str) -> bool:
    return task in DRAW_TASKS


def score_shape_for_task(task: str) -> str:
    task = normalize_task(task)
    if task == "draw_circle":
        return "circle"
    if task == "draw_square":
        return "square"
    raise ValueError(
        f"task {task!r} does not have a whiteboard scorer; "
        "use draw_circle or draw_square"
    )


@dataclass
class BatchSession:
    dataset_root: Path
    batch_id: str | None = None
    batch_dir: Path | None = None
    started_wall_ns: int = 0
    started_perf_ns: int = 0
    episode_counter: int = 0
    episodes: list[dict] = field(default_factory=list)
    anchor: dict | None = None
    picture_anchor: dict | None = None
    task: str = ""

    def start(self, resume_batch: Path | None = None) -> None:
        if resume_batch is not None:
            self._resume(resume_batch)
            self.write_metadata(status="open")
            return

        self.dataset_root.mkdir(parents=True, exist_ok=True)
        self.batch_id = f"batch_{datetime.now().strftime('%Y%m%d-%H%M%S')}"
        self.batch_dir = self.dataset_root / self.batch_id
        self.batch_dir.mkdir(parents=True, exist_ok=False)
        self.started_wall_ns = time.time_ns()
        self.started_perf_ns = time.perf_counter_ns()
        self.write_metadata(status="open")

    def _resume(self, resume_batch: Path) -> None:
        self.batch_dir = resume_batch.resolve()
        if not self.batch_dir.is_dir():
            raise FileNotFoundError(f"resume batch does not exist: {self.batch_dir}")
        self.dataset_root = self.batch_dir.parent
        self.batch_id = self.batch_dir.name

        metadata_path = self.batch_dir / "batch_metadata.json"
        metadata = {}
        if metadata_path.exists():
            with metadata_path.open("r", encoding="utf-8") as f:
                metadata = json.load(f)
        self.started_wall_ns = int(metadata.get("t_batch_start_wall_ns", time.time_ns()))
        self.started_perf_ns = int(metadata.get("t_batch_start_perf_ns", time.perf_counter_ns()))
        self.episodes = list(metadata.get("episodes", []))
        self.anchor = metadata.get("anchor")
        self.picture_anchor = metadata.get("picture_anchor")
        # Restore the task from the batch unless the CLI already set one (which
        # takes precedence). Without this, resuming a draw batch without --task
        # falls back to "" and `e` returns to the start anchor instead of the
        # picture anchor.
        if not self.task:
            self.task = str(metadata.get("task", "") or "")

        anchor_path = self.batch_dir / "anchor.json"
        if anchor_path.exists():
            with anchor_path.open("r", encoding="utf-8") as f:
                self.anchor = json.load(f)
        picture_anchor_path = self.batch_dir / "picture_anchor.json"
        if picture_anchor_path.exists():
            with picture_anchor_path.open("r", encoding="utf-8") as f:
                self.picture_anchor = json.load(f)

        self.episode_counter = self._infer_episode_counter()

    def _infer_episode_counter(self) -> int:
        max_counter = 0
        for episode in self.episodes:
            episode_id = str(episode.get("episode_id", ""))
            try:
                max_counter = max(max_counter, int(episode_id.rsplit("_", 1)[-1]))
            except ValueError:
                pass
        if self.batch_dir is not None:
            for episode_dir in self.batch_dir.glob("episode_*"):
                try:
                    max_counter = max(max_counter, int(episode_dir.name.rsplit("_", 1)[-1]))
                except ValueError:
                    pass
        return max_counter

    def next_episode(self) -> tuple[str, Path]:
        if self.batch_dir is None:
            raise RuntimeError("batch has not been started")
        self.episode_counter += 1
        episode_id = f"episode_{self.episode_counter:06d}"
        return episode_id, self.batch_dir / episode_id

    def add_episode(
        self,
        *,
        episode_id: str,
        episode_dir: Path | str,
        start_confirmed_wall_ns: int,
        start_confirmed_perf_ns: int,
    ) -> None:
        self.episodes.append(
            {
                "episode_id": episode_id,
                "episode_dir": str(episode_dir),
                "status": "recording",
                "t_robot_start_wall_ns": start_confirmed_wall_ns,
                "t_robot_start_perf_ns": start_confirmed_perf_ns,
            }
        )
        self.write_metadata(status="open")

    def finish_episode(
        self,
        *,
        episode_id: str,
        robot_stop_wall_ns: int,
        robot_stop_perf_ns: int,
    ) -> None:
        for episode in reversed(self.episodes):
            if episode["episode_id"] == episode_id:
                episode["status"] = "complete"
                episode["t_robot_stop_wall_ns"] = robot_stop_wall_ns
                episode["t_robot_stop_perf_ns"] = robot_stop_perf_ns
                break
        self.write_metadata(status="open")

    def stop_episode_pending_outcome(
        self,
        *,
        episode_id: str,
        robot_stop_wall_ns: int,
        robot_stop_perf_ns: int,
    ) -> None:
        for episode in reversed(self.episodes):
            if episode["episode_id"] == episode_id:
                episode["status"] = "pending_outcome"
                episode["t_robot_stop_wall_ns"] = robot_stop_wall_ns
                episode["t_robot_stop_perf_ns"] = robot_stop_perf_ns
                episode["pending_outcome_wall_ns"] = time.time_ns()
                episode["pending_outcome_perf_ns"] = time.perf_counter_ns()
                break
        self.write_metadata(status="open")

    def mark_episode_incomplete(
        self,
        *,
        episode_id: str,
        robot_stop_wall_ns: int,
        robot_stop_perf_ns: int,
        reason: str = "",
    ) -> None:
        """Keep a partially-recorded episode (a camera died mid-episode). The
        portion before the camera loss -- both cameras healthy -- is valid data;
        it is kept, marked 'incomplete', for the operator to use or exclude."""
        for episode in reversed(self.episodes):
            if episode["episode_id"] == episode_id:
                episode["status"] = "incomplete"
                episode["outcome"] = "incomplete"
                episode["incomplete_reason"] = reason
                episode["t_robot_stop_wall_ns"] = robot_stop_wall_ns
                episode["t_robot_stop_perf_ns"] = robot_stop_perf_ns
                episode["incomplete_wall_ns"] = time.time_ns()
                episode["incomplete_perf_ns"] = time.perf_counter_ns()
                break
        self.write_metadata(status="open")

    def discard_episode(
        self,
        *,
        episode_id: str,
        robot_stop_wall_ns: int,
        robot_stop_perf_ns: int,
        episode_dir: Path | str,
    ) -> None:
        for episode in reversed(self.episodes):
            if episode["episode_id"] == episode_id:
                episode["status"] = "discarded"
                episode["t_robot_stop_wall_ns"] = robot_stop_wall_ns
                episode["t_robot_stop_perf_ns"] = robot_stop_perf_ns
                episode["episode_dir"] = str(episode_dir)
                episode["discarded_wall_ns"] = time.time_ns()
                episode["discarded_perf_ns"] = time.perf_counter_ns()
                break
        self.write_metadata(status="open")

    def mark_episode_outcome(self, *, episode_id: str, success: bool) -> None:
        for episode in reversed(self.episodes):
            if episode["episode_id"] == episode_id:
                episode["status"] = "complete" if success else "discarded"
                episode["outcome"] = "success" if success else "fail"
                episode["outcome_wall_ns"] = time.time_ns()
                episode["outcome_perf_ns"] = time.perf_counter_ns()
                break
        else:
            raise RuntimeError(f"could not find pending episode {episode_id}")
        self.write_metadata(status="open")

    def outcome_counts(self) -> tuple[int, int, int]:
        """(success, fail, incomplete) totals across the batch, by outcome."""
        success = sum(1 for e in self.episodes if e.get("outcome") == "success")
        fail = sum(1 for e in self.episodes if e.get("outcome") == "fail")
        incomplete = sum(1 for e in self.episodes if e.get("status") == "incomplete")
        return success, fail, incomplete

    def remove_episode(self, *, episode_id: str) -> None:
        self.episodes = [
            episode
            for episode in self.episodes
            if episode.get("episode_id") != episode_id
        ]
        self.episode_counter = self._infer_episode_counter()
        self.write_metadata(status="open")

    def anchor_locked(self) -> bool:
        return self.anchor is not None and bool(self.episodes)

    def set_anchor(self, anchor: dict) -> None:
        if self.batch_dir is None:
            raise RuntimeError("batch has not been started")
        if self.anchor_locked():
            raise RuntimeError("anchor is locked after data collection starts")
        self.anchor = dict(anchor)
        self.anchor["saved_wall_ns"] = time.time_ns()
        self.anchor["saved_perf_ns"] = time.perf_counter_ns()
        with (self.batch_dir / "anchor.json").open("w", encoding="utf-8") as f:
            json.dump(self.anchor, f, indent=2)
        self.write_metadata(status="open")

    def set_picture_anchor(self, anchor: dict) -> None:
        if self.batch_dir is None:
            raise RuntimeError("batch has not been started")
        self.picture_anchor = dict(anchor)
        self.picture_anchor["saved_wall_ns"] = time.time_ns()
        self.picture_anchor["saved_perf_ns"] = time.perf_counter_ns()
        with (self.batch_dir / "picture_anchor.json").open("w", encoding="utf-8") as f:
            json.dump(self.picture_anchor, f, indent=2)
        self.write_metadata(status="open")

    def write_metadata(self, *, status: str) -> None:
        if self.batch_dir is None:
            return
        total_episode_count = len(self.episodes)
        success_episode_count = sum(
            1
            for episode in self.episodes
            if episode.get("status") == "complete"
        )
        discarded_episode_count = sum(
            1
            for episode in self.episodes
            if episode.get("status") == "discarded"
        )
        incomplete_episode_count = sum(
            1
            for episode in self.episodes
            if episode.get("status") == "incomplete"
        )
        payload = {
            "batch_id": self.batch_id,
            "batch_dir": str(self.batch_dir),
            "status": status,
            "t_batch_start_wall_ns": self.started_wall_ns,
            "t_batch_start_perf_ns": self.started_perf_ns,
            "episode_count": total_episode_count,
            "total_episode_count": total_episode_count,
            "success_episode_count": success_episode_count,
            "discarded_episode_count": discarded_episode_count,
            "incomplete_episode_count": incomplete_episode_count,
            "next_episode_index": self.episode_counter + 1,
            "anchor_locked": self.anchor_locked(),
            "task": self.task,
            "episodes": self.episodes,
        }
        if self.anchor is not None:
            payload["anchor"] = self.anchor
        if self.picture_anchor is not None:
            payload["picture_anchor"] = self.picture_anchor
        if status == "closed":
            payload["t_batch_stop_wall_ns"] = time.time_ns()
            payload["t_batch_stop_perf_ns"] = time.perf_counter_ns()
        with (self.batch_dir / "batch_metadata.json").open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)


@dataclass
class UiFeedback:
    message: str = "READY"
    color: tuple[int, int, int] = (0, 180, 0)
    updated_perf_ns: int = field(default_factory=time.perf_counter_ns)
    anchor_summary: str = "start anchor: unset"
    picture_anchor_summary: str = "picture anchor: unset"
    robot_summary: str = "robot: unknown"
    # A sticky message stays on screen (no 5s fade) until a key clears it.
    sticky: bool = False

    def set(
        self,
        message: str,
        *,
        color: tuple[int, int, int] = (255, 255, 255),
        anchor_summary: str | None = None,
        picture_anchor_summary: str | None = None,
        robot_summary: str | None = None,
        sticky: bool = False,
    ) -> None:
        self.message = message
        self.color = color
        self.updated_perf_ns = time.perf_counter_ns()
        self.sticky = sticky
        if anchor_summary is not None:
            self.anchor_summary = anchor_summary
        if picture_anchor_summary is not None:
            self.picture_anchor_summary = picture_anchor_summary
        if robot_summary is not None:
            self.robot_summary = robot_summary

    def display_message(self) -> str:
        if self.sticky:
            return self.message
        age_s = (time.perf_counter_ns() - self.updated_perf_ns) / 1e9
        if age_s > 5.0:
            return ""
        return self.message


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Standalone D435/D405 recorder. It records camera data in a separate "
            "process and is controlled by local UDP START/STOP packets."
        )
    )
    parser.add_argument("--robot-host", default=DEFAULT_ROBOT_HOST,
                        help="robot controller recording request host")
    parser.add_argument("--robot-port", type=int, default=DEFAULT_ROBOT_PORT,
                        help="robot controller recording request port")
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=DEFAULT_DATASET_ROOT,
        help="fallback dataset root for manual/local START commands",
    )
    parser.add_argument("--external-serial", help="optional serial for D435/external")
    parser.add_argument("--wrist-serial", help="optional serial for D405/wrist")
    parser.add_argument(
        "--no-wrist",
        action="store_true",
        help="disable the D405/wrist camera and record with the D435/external only",
    )
    parser.add_argument("--return-duration", type=float, default=2.0,
                        help="seconds for robot smooth return-to-anchor")
    parser.add_argument(
        "--camera-stall-warn-s", type=float, default=0.5,
        help="while recording, warn if a camera delivers no frame for this many "
             "seconds (normal inter-frame gap is ~0.033s)",
    )
    parser.add_argument(
        "--camera-stall-abort-s", type=float, default=1.0,
        help="while recording, auto-discard the episode if a camera delivers no "
             "frame for this many seconds (unless --no-camera-auto-abort)",
    )
    parser.add_argument(
        "--no-camera-auto-abort", action="store_true",
        help="only warn on camera stalls; do not auto-discard the episode",
    )
    parser.add_argument("--resume-batch", type=Path,
                        help="resume an existing dataset/batch_* directory")
    parser.add_argument(
        "--task",
        default="",
        choices=["", "draw", "draw_circle", "draw_square"],
        help=(
            "optional task mode. Use draw_circle or draw_square to enable "
            "picture-anchor whiteboard scoring. draw is kept as an alias for draw_circle."
        ),
    )
    parser.add_argument(
        "--picture-settle-s",
        type=float,
        default=0.5,
        help="extra seconds to wait after returning to the picture anchor before capture",
    )
    parser.add_argument("--board-width-cm", type=float, default=DEFAULT_BOARD_WIDTH_CM)
    parser.add_argument("--board-height-cm", type=float, default=DEFAULT_BOARD_HEIGHT_CM)
    parser.add_argument("--pixels-per-cm", type=float, default=20.0)
    parser.add_argument("--circle-dark-threshold", type=int, default=90)
    parser.add_argument("--circle-min-area", type=int, default=300)
    parser.add_argument("--circle-margin-x", type=int, default=40)
    parser.add_argument("--circle-margin-y", type=int, default=60)
    parser.add_argument("--list", action="store_true", help="list RealSense devices and exit")
    parser.add_argument(
        "--force-stats", action="store_true",
        help=(
            "after each episode finishes recording, compute the mean and std of the "
            "contact force (|corrected_F| > 1.5 N) from that episode's robot_control.csv "
            "and show it in the GUI feedback overlay (appended to the saved message)."
        ),
    )
    parser.add_argument(
        "--force-stats-threshold", type=float, default=1.5,
        help="contact-force threshold in N for --force-stats (default 1.5)",
    )
    parser.add_argument(
        "--force-fail-limit", type=float, default=50.0,
        help=(
            "software force cap in N: if an episode's max raw |F| exceeds this, it "
            "is auto-marked FAILURE on stop (overrides auto-success/manual t/f). "
            "Set 0 to disable. Independent of the ~75N hardware stop."
        ),
    )
    return parser.parse_args()


def request_robot(
    *,
    host: str,
    port: int,
    message: str,
    timeout_s: float = 1.0,
) -> str:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.settimeout(timeout_s)
    try:
        sock.sendto(message.encode("utf-8"), (host, port))
        reply, _addr = sock.recvfrom(4096)
        return reply.decode("utf-8", errors="replace").strip()
    finally:
        sock.close()


def validate_recorded_episode_media(
    episode_dir: Path,
    *,
    expected_cameras: tuple[str, ...] = ("external", "wrist"),
) -> list[str]:
    problems: list[str] = []
    for camera in expected_cameras:
        frames_path = episode_dir / f"{camera}_frames.csv"
        if not frames_path.exists():
            problems.append(f"{camera}_frames.csv missing")
        else:
            with frames_path.open("r", encoding="utf-8", newline="") as f:
                row_count = max(0, sum(1 for _line in f) - 1)
            if row_count <= 0:
                problems.append(f"{camera}_frames.csv has no frames")

        video_path = episode_dir / f"{camera}.mp4"
        if not video_path.exists():
            problems.append(f"{camera}.mp4 missing")
            continue
        cap = cv2.VideoCapture(str(video_path))
        opened = cap.isOpened()
        ok, frame = cap.read() if opened else (False, None)
        cap.release()
        if not opened or not ok or frame is None:
            problems.append(f"{camera}.mp4 cannot decode first frame")
    return problems


def contact_force_stats_summary(
    episode_dir: Path,
    *,
    threshold_n: float = 1.5,
) -> str:
    """Compute mean/std of the contact-force magnitude (|corrected_F| > threshold)
    from the episode's robot_control.csv and return a short one-line summary for
    display in the GUI feedback overlay (no file is written).

    robot_control.csv is written by the robot-side logger into the same episode
    dir, so it is present once the robot has stopped recording this episode.
    """
    csv_path = episode_dir / "robot_control.csv"
    if not csv_path.exists():
        return "F-stats: robot_control.csv not found"

    # Prefer the gravity/wire-compensated contact force; fall back to raw sensor F.
    col_sets = (
        ("corrected_Fx_N", "corrected_Fy_N", "corrected_Fz_N"),
        ("Fx_N", "Fy_N", "Fz_N"),
    )
    mags: list[float] = []
    total = 0
    force_cols: tuple[str, str, str] | None = None
    try:
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            fields = reader.fieldnames or []
            for cols in col_sets:
                if all(c in fields for c in cols):
                    force_cols = cols
                    break
            if force_cols is None:
                return "F-stats: no force columns in CSV"
            cx, cy, cz = force_cols
            for row in reader:
                total += 1
                try:
                    fx = float(row[cx]); fy = float(row[cy]); fz = float(row[cz])
                except (TypeError, ValueError):
                    continue
                mag = math.sqrt(fx * fx + fy * fy + fz * fz)
                if mag > threshold_n:
                    mags.append(mag)
    except OSError as error:
        return f"F-stats: read failed ({error})"

    n = len(mags)
    if not n:
        return f"F-stats: no |F|>{threshold_n:g}N (of {total})"
    mean = sum(mags) / n
    std = math.sqrt(sum((m - mean) ** 2 for m in mags) / n)
    return (
        f"F>{threshold_n:g}N: mean={mean:.2f} std={std:.2f} N (n={n}/{total})"
    )


def request_start_from_robot(
    recorder: RealSenseEpisodeRecorder,
    *,
    batch: BatchSession,
    robot_host: str,
    robot_port: int,
) -> str:
    if recorder.recording:
        print("[camera-ui] already recording")
        return "already recording"

    request_id = uuid.uuid4().hex
    episode_id, episode_dir = batch.next_episode()
    request_wall_ns = time.time_ns()
    request_perf_ns = time.perf_counter_ns()
    message = (
        f"REQUEST_START|{request_id}|{episode_id}|{episode_dir}|"
        f"{request_wall_ns}|{request_perf_ns}"
    )
    reply = request_robot(host=robot_host, port=robot_port, message=message)
    parts = [part.strip() for part in reply.split("|")]
    if len(parts) != 6 or parts[0] != "START_CONFIRMED" or parts[1] != request_id:
        raise RuntimeError(f"unexpected robot start reply: {reply}")

    _cmd, _request_id, confirmed_episode_id, confirmed_episode_dir, robot_wall_ns, robot_perf_ns = parts
    batch.add_episode(
        episode_id=confirmed_episode_id,
        episode_dir=confirmed_episode_dir,
        start_confirmed_wall_ns=int(robot_wall_ns),
        start_confirmed_perf_ns=int(robot_perf_ns),
    )
    recorder.start(
        episode_dir=confirmed_episode_dir,
        episode_id=confirmed_episode_id,
        command_start_wall_ns=int(robot_wall_ns),
        command_start_perf_ns=int(robot_perf_ns),
    )
    return f"recording {confirmed_episode_id}"


def request_stop_from_robot(
    recorder: RealSenseEpisodeRecorder,
    *,
    batch: BatchSession,
    robot_host: str,
    robot_port: int,
    force_stats: bool = False,
    force_stats_threshold: float = 1.5,
    incomplete_ok: bool = False,
    force_incomplete: bool = False,
) -> tuple[str, Path | None, str | None]:
    if not recorder.recording:
        print("[camera-ui] not recording")
        return "not recording", None, None

    request_id = uuid.uuid4().hex
    episode_id = "" if recorder.episode_dir is None else recorder.episode_dir.name
    request_wall_ns = time.time_ns()
    request_perf_ns = time.perf_counter_ns()
    message = f"REQUEST_STOP|{request_id}|{episode_id}|{request_wall_ns}|{request_perf_ns}"
    reply = request_robot(host=robot_host, port=robot_port, message=message)
    parts = [part.strip() for part in reply.split("|")]
    if len(parts) != 5 or parts[0] != "STOP_CONFIRMED" or parts[1] != request_id:
        raise RuntimeError(f"unexpected robot stop reply: {reply}")

    _cmd, _request_id, confirmed_episode_id, robot_stop_wall_ns, robot_stop_perf_ns = parts
    episode_dir = None if recorder.episode_dir is None else Path(recorder.episode_dir)
    recorder.stop()
    if episode_dir is None:
        raise RuntimeError("recorder stopped but episode_dir was missing")

    media_problems = validate_recorded_episode_media(
        episode_dir,
        expected_cameras=recorder.enabled_camera_labels(),
    )
    if force_incomplete:
        # Caller (camera-stall watchdog) already knows a camera died, so mark
        # this episode incomplete unconditionally -- media validation can miss a
        # short-but-nonempty truncated clip and would otherwise send it to the
        # normal pending-outcome path.
        reason = "; ".join(media_problems) if media_problems else "camera stall (frame stream stopped)"
        batch.mark_episode_incomplete(
            episode_id=confirmed_episode_id,
            robot_stop_wall_ns=int(robot_stop_wall_ns),
            robot_stop_perf_ns=int(robot_stop_perf_ns),
            reason=reason,
        )
        message = f"saved {confirmed_episode_id} as INCOMPLETE (valid up to camera loss): {reason}"
        print(f"[camera-ui] {message}")
        return message, episode_dir, confirmed_episode_id
    if media_problems:
        problem_text = "; ".join(media_problems)
        if incomplete_ok:
            # A camera died mid-episode: keep the partial recording instead of
            # deleting it. The pre-failure portion (both cameras healthy) is a
            # valid trajectory; mark it 'incomplete' so it can be used or excluded.
            batch.mark_episode_incomplete(
                episode_id=confirmed_episode_id,
                robot_stop_wall_ns=int(robot_stop_wall_ns),
                robot_stop_perf_ns=int(robot_stop_perf_ns),
                reason=problem_text,
            )
            message = (
                f"saved {confirmed_episode_id} as INCOMPLETE (valid up to camera loss): {problem_text}"
            )
            print(f"[camera-ui] {message}")
            return message, episode_dir, confirmed_episode_id
        if episode_dir.exists():
            shutil.rmtree(episode_dir)
        batch.remove_episode(episode_id=confirmed_episode_id)
        message = f"not saved {confirmed_episode_id}: mp4/frame problem: {problem_text}"
        print(f"[camera-ui] {message}")
        return message, None, None

    batch.stop_episode_pending_outcome(
        episode_id=confirmed_episode_id,
        robot_stop_wall_ns=int(robot_stop_wall_ns),
        robot_stop_perf_ns=int(robot_stop_perf_ns),
    )
    saved_message = f"saved {confirmed_episode_id}; waiting for t/f"
    if force_stats:
        summary = contact_force_stats_summary(
            episode_dir, threshold_n=force_stats_threshold
        )
        saved_message = f"{saved_message} | {summary}"
    return saved_message, episode_dir, confirmed_episode_id


def request_discard_from_robot(
    recorder: RealSenseEpisodeRecorder,
    *,
    batch: BatchSession,
    robot_host: str,
    robot_port: int,
) -> tuple[str, Path | None]:
    if not recorder.recording:
        print("[camera-ui] not recording")
        return "not recording", None

    if recorder.episode_dir is None:
        raise RuntimeError("recorder is recording but episode_dir is missing")

    request_id = uuid.uuid4().hex
    episode_dir = Path(recorder.episode_dir)
    episode_id = episode_dir.name
    request_wall_ns = time.time_ns()
    request_perf_ns = time.perf_counter_ns()
    message = f"REQUEST_DISCARD|{request_id}|{episode_id}|{request_wall_ns}|{request_perf_ns}"
    _t = time.perf_counter()
    reply = request_robot(host=robot_host, port=robot_port, message=message)
    t_robot = time.perf_counter() - _t
    parts = [part.strip() for part in reply.split("|")]
    if len(parts) != 5 or parts[0] != "DISCARD_CONFIRMED" or parts[1] != request_id:
        raise RuntimeError(f"unexpected robot discard reply: {reply}")

    _cmd, _request_id, confirmed_episode_id, robot_stop_wall_ns, robot_stop_perf_ns = parts
    _t = time.perf_counter()
    recorder.stop()
    t_stop = time.perf_counter() - _t
    _t = time.perf_counter()
    if episode_dir.exists():
        shutil.rmtree(episode_dir)
    t_rmtree = time.perf_counter() - _t
    batch.remove_episode(episode_id=confirmed_episode_id)
    print(f"[timing] discard: robot={t_robot:.2f}s stop(finalize)={t_stop:.2f}s rmtree={t_rmtree:.2f}s")
    return f"discarded {confirmed_episode_id}; not saved", None


def anchor_summary(anchor: dict) -> str:
    return (
        f"start anchor: x={float(anchor['x_m']):.4f} y={float(anchor['y_m']):.4f} "
        f"z={float(anchor['z_m']):.4f} yaw={float(anchor['yaw_deg']):.1f}"
    )


def picture_anchor_summary(anchor: dict) -> str:
    return (
        f"picture anchor: x={float(anchor['x_m']):.4f} y={float(anchor['y_m']):.4f} "
        f"z={float(anchor['z_m']):.4f} yaw={float(anchor['yaw_deg']):.1f}"
    )


def request_set_anchor(*, robot_host: str, robot_port: int) -> tuple[str, dict]:
    request_id = uuid.uuid4().hex
    message = f"REQUEST_SET_ANCHOR|{request_id}|{time.time_ns()}|{time.perf_counter_ns()}"
    reply = request_robot(host=robot_host, port=robot_port, message=message)
    parts = [part.strip() for part in reply.split("|")]
    if len(parts) != 6 or parts[0] != "ANCHOR_CONFIRMED" or parts[1] != request_id:
        raise RuntimeError(f"unexpected anchor reply: {reply}")
    anchor = {
        "x_m": float(parts[2]),
        "y_m": float(parts[3]),
        "z_m": float(parts[4]),
        "yaw_deg": float(parts[5]),
        "source": "robot_current_pose",
    }
    summary = anchor_summary(anchor)
    print(f"[camera-ui] anchor set {summary}")
    return summary, anchor


def request_load_anchor(
    *,
    robot_host: str,
    robot_port: int,
    anchor: dict,
) -> str:
    request_id = uuid.uuid4().hex
    message = (
        f"REQUEST_LOAD_ANCHOR|{request_id}|"
        f"{float(anchor['x_m'])}|{float(anchor['y_m'])}|"
        f"{float(anchor['z_m'])}|{float(anchor['yaw_deg'])}|"
        f"{time.time_ns()}|{time.perf_counter_ns()}"
    )
    reply = request_robot(host=robot_host, port=robot_port, message=message)
    parts = [part.strip() for part in reply.split("|")]
    if len(parts) != 6 or parts[0] != "ANCHOR_LOADED" or parts[1] != request_id:
        raise RuntimeError(f"unexpected load anchor reply: {reply}")
    loaded = {
        "x_m": float(parts[2]),
        "y_m": float(parts[3]),
        "z_m": float(parts[4]),
        "yaw_deg": float(parts[5]),
    }
    summary = anchor_summary(loaded)
    print(f"[camera-ui] anchor loaded {summary}")
    return summary


def request_return_anchor(
    *,
    robot_host: str,
    robot_port: int,
    duration_s: float,
) -> str:
    request_id = uuid.uuid4().hex
    message = (
        f"REQUEST_RETURN_ANCHOR|{request_id}|"
        f"{time.time_ns()}|{time.perf_counter_ns()}|{duration_s}"
    )
    reply = request_robot(host=robot_host, port=robot_port, message=message)
    parts = [part.strip() for part in reply.split("|")]
    if len(parts) != 3 or parts[0] != "RETURN_CONFIRMED" or parts[1] != request_id:
        raise RuntimeError(f"unexpected return reply: {reply}")
    message = f"returning to anchor ({float(parts[2]):.2f}s)"
    print(f"[camera-ui] {message}")
    return message


def capture_and_score_whiteboard(
    recorder: RealSenseEpisodeRecorder,
    *,
    episode_dir: Path,
    score_shape: str,
    board_width_cm: float,
    board_height_cm: float,
    pixels_per_cm: float,
    dark_threshold: int,
    min_area: int,
    margin_x: int,
    margin_y: int,
) -> str:
    for _ in range(10):
        recorder.poll_cameras()
        time.sleep(0.03)

    external_image, _wrist_image = recorder.latest_images()
    if external_image is None:
        raise RuntimeError("no D435 frame available for whiteboard capture")

    analysis_dir = episode_dir / "whiteboard_score"
    analysis_dir.mkdir(parents=True, exist_ok=True)

    raw_path = analysis_dir / "d435_whiteboard_raw.png"
    corrected_path = analysis_dir / "whiteboard_corrected.png"
    debug_path = analysis_dir / "whiteboard_debug_overlay.png"
    mask_path = analysis_dir / f"{score_shape}_mask.png"
    overlay_path = analysis_dir / f"{score_shape}_overlay.png"
    score_path = analysis_dir / f"{score_shape}_score.json"

    if not cv2.imwrite(str(raw_path), external_image):
        raise OSError(f"could not write {raw_path}")

    corners, tag_payload = tag_board_corners_from_image(
        external_image,
        board_order=DEFAULT_BOARD_ORDER,
    )
    corrected = warp_tag_board(
        external_image,
        corners,
        board_width_cm=board_width_cm,
        board_height_cm=board_height_cm,
        pixels_per_cm=pixels_per_cm,
    )
    mask = extract_marker_mask(
        corrected,
        dark_threshold=dark_threshold,
        margin_x=margin_x,
        margin_y=margin_y,
    )
    if score_shape == "circle":
        score = score_circle(mask, min_area=min_area)
        overlay = draw_circle_score_overlay(corrected, mask, score)
    elif score_shape == "square":
        score = score_square(mask, min_area=min_area)
        overlay = draw_square_score_overlay(corrected, mask, score)
    else:
        raise ValueError(f"unsupported score shape: {score_shape}")

    cv2.imwrite(str(corrected_path), corrected)
    draw_apriltag_board_overlay(external_image, corners, debug_path, board_order=DEFAULT_BOARD_ORDER)
    cv2.imwrite(str(mask_path), mask)
    cv2.imwrite(str(overlay_path), overlay)

    score_payload = {
        **score,
        "rectification": tag_payload,
        "source_image": raw_path.name,
        "corrected_image": corrected_path.name,
        "debug_overlay": debug_path.name,
        "score_shape": score_shape,
        f"{score_shape}_mask": mask_path.name,
        f"{score_shape}_overlay": overlay_path.name,
        "board_width_cm": board_width_cm,
        "board_height_cm": board_height_cm,
        "pixels_per_cm": pixels_per_cm,
        "apriltag_detector": "pupil",
        "tag_corner_mode": "outer",
        "captured_wall_ns": time.time_ns(),
        "captured_perf_ns": time.perf_counter_ns(),
    }
    score_path.write_text(json.dumps(score_payload, indent=2) + "\n", encoding="utf-8")

    if score_shape == "circle":
        circle = score_payload["circle"]
        message = (
            f"circle scored: combined={float(circle['combined_score']):.1f} "
            f"gap={float(circle['max_gap_deg']):.1f}deg "
            f"width={float(circle['stroke_width_consistency']['mean_width_px']):.1f}px"
        )
    else:
        square = score_payload["square"]
        message = (
            f"square scored: combined={float(square['combined_score']):.1f} "
            f"gaps={int(square['gap_count'])} "
            f"max_gap={float(square['max_gap_px']):.1f}px "
            f"width={float(square['stroke_width_consistency']['mean_width_px']):.1f}px"
        )
    print(f"[camera-ui] {message} -> {analysis_dir}")
    return message


def return_to_specific_anchor(
    *,
    anchor: dict,
    robot_host: str,
    robot_port: int,
    duration_s: float,
) -> str:
    request_load_anchor(
        robot_host=robot_host,
        robot_port=robot_port,
        anchor=anchor,
    )
    return request_return_anchor(
        robot_host=robot_host,
        robot_port=robot_port,
        duration_s=duration_s,
    )


def request_cancel_return(*, robot_host: str, robot_port: int) -> str:
    request_id = uuid.uuid4().hex
    message = f"REQUEST_CANCEL_RETURN|{request_id}|{time.time_ns()}|{time.perf_counter_ns()}"
    reply = request_robot(host=robot_host, port=robot_port, message=message)
    parts = [part.strip() for part in reply.split("|")]
    if len(parts) != 3 or parts[0] != "CANCEL_RETURN_CONFIRMED" or parts[1] != request_id:
        raise RuntimeError(f"unexpected cancel reply: {reply}")
    message = "return cancelled" if parts[2] == "1" else "no active return"
    print(f"[camera-ui] {message}")
    return message


def _key_hint_line(task: str, pending: bool) -> str:
    if pending:
        return "t success    f fail    l auto-success    g force-plot    q quit"
    if is_draw_task(task):
        return ("p pic-anchor    a anchor    s start    e save+photo    "
                "d discard    r return    l auto    v review    g force-plot    c cancel    q quit")
    return ("a anchor    s start    e save+return    d discard    "
            "r return    l auto-success    v review    g force-plot    c cancel    q quit")


def _bgr_to_rgb(color: tuple[int, int, int]) -> tuple[int, int, int]:
    b, g, r = color
    return (r, g, b)


def _render_panel_pil(
    width: int,
    *,
    recording: bool,
    message: str,
    message_color_bgr: tuple[int, int, int],
    robot_summary: str,
    success: int,
    fail: int,
    incomplete: int,
    pending_id: str | None,
    key_line: str,
) -> np.ndarray:
    BG = (22, 23, 29)
    accent = (236, 82, 82) if recording else (74, 192, 112)
    status = "REC" if recording else "READY"

    f_status = _ui_font(19, bold=True)
    f_label = _ui_font(16)
    f_num = _ui_font(19, bold=True)
    f_msg = _ui_font(17, bold=True)
    f_body = _ui_font(15)
    f_keys = _ui_font(13)

    pad = 22
    top = 18
    pill_h = 34
    line1_mid = top + pill_h // 2
    y_msg = top + pill_h + 24
    y_robot = y_msg + 28
    y_pending = y_robot + 27 if pending_id else y_robot
    y_keys = (y_pending + 27) if pending_id else (y_robot + 28)
    height = y_keys + 24

    img = Image.new("RGB", (width, height), BG)
    d = ImageDraw.Draw(img)
    # top accent strip + hairline separator from the camera image
    d.rectangle([0, 0, width, 3], fill=accent)

    # --- row 1: status pill + success / fail / total ---
    pill_tw = d.textlength(status, font=f_status)
    pill_w = int(pill_tw) + 30
    d.rounded_rectangle([pad, top, pad + pill_w, top + pill_h], radius=9, fill=accent)
    d.text((pad + pill_w / 2, line1_mid), status, font=f_status,
           fill=(20, 22, 26), anchor="mm")

    def stat(x: int, label: str, value: int, num_color) -> int:
        d.text((x, line1_mid), label, font=f_label, fill=(148, 152, 163), anchor="lm")
        x += int(d.textlength(label + " ", font=f_label))
        d.text((x, line1_mid), str(value), font=f_num, fill=num_color, anchor="lm")
        return x + int(d.textlength(str(value), font=f_num)) + 26

    cx = pad + pill_w + 22
    cx = stat(cx, "success", success, (96, 216, 132))
    cx = stat(cx, "fail", fail, (238, 100, 100))
    cx = stat(cx, "incomplete", incomplete, (255, 176, 64))
    stat(cx, "total", success + fail + incomplete, (208, 212, 220))

    # --- message / robot / pending / keys ---
    if message:
        d.text((pad, y_msg), message, font=f_msg,
               fill=_bgr_to_rgb(message_color_bgr), anchor="lm")
    d.text((pad, y_robot), robot_summary, font=f_body, fill=(150, 170, 224), anchor="lm")
    if pending_id:
        d.text((pad, y_pending), f"pending  {pending_id}   —   press  t / f",
               font=f_msg, fill=(244, 200, 92), anchor="lm")
    d.text((pad, y_keys), key_line, font=f_keys, fill=(126, 129, 141), anchor="lm")

    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def _render_panel_cv2(
    width: int, *, recording, message, message_color_bgr, robot_summary,
    success, fail, incomplete, pending_id, key_line,
) -> np.ndarray:
    # Minimal fallback if Pillow is unavailable.
    accent = (66, 66, 232) if recording else (80, 176, 80)
    rows = 4 + (1 if pending_id else 0)
    h = 18 + rows * 26 + 8
    panel = np.full((h, width, 3), 30, dtype=np.uint8)
    cv2.rectangle(panel, (0, 0), (width - 1, 4), accent, -1)
    F = cv2.FONT_HERSHEY_SIMPLEX

    def txt(t, x, y, sc, col, th=1):
        cv2.putText(panel, t, (x, y), F, sc, col, th, cv2.LINE_AA)
        return x + cv2.getTextSize(t, F, sc, th)[0][0]

    status = "REC" if recording else "READY"
    bw = cv2.getTextSize(status, F, 0.6, 2)[0][0] + 22
    cv2.rectangle(panel, (16, 13), (16 + bw, 41), accent, -1)
    txt(status, 27, 33, 0.6, (25, 25, 25), 2)
    x = 16 + bw + 24
    x = txt(f"success {success}", x, 33, 0.6, (90, 216, 90), 2) + 26
    x = txt(f"fail {fail}", x, 33, 0.6, (90, 90, 232), 2) + 26
    x = txt(f"incomplete {incomplete}", x, 33, 0.6, (64, 176, 255), 2) + 26
    txt(f"total {success + fail + incomplete}", x, 33, 0.6, (215, 215, 215), 2)
    y = 64
    if message:
        txt(message, 16, y, 0.55, message_color_bgr)
    y += 26
    txt(robot_summary, 16, y, 0.5, (190, 205, 255))
    y += 26
    if pending_id:
        txt(f"pending {pending_id} -- press t / f", 16, y, 0.55, (60, 216, 232))
        y += 26
    txt(key_line, 16, y, 0.44, (150, 150, 150))
    return panel


def _episode_outcome_label(ep: dict) -> tuple[str, tuple[int, int, int]]:
    """(text, RGB color) describing an episode's outcome for the recovery list."""
    outcome = ep.get("outcome")
    status = ep.get("status")
    deleted = " [files deleted]" if ep.get("files_deleted") else ""
    if outcome == "success":
        return "success" + deleted, (96, 216, 132)
    if status == "incomplete":
        return "incomplete (camera lost, partial)" + deleted, (255, 176, 64)
    if outcome == "fail":
        return "fail" + deleted, (238, 100, 100)
    if status == "discarded":
        return "discarded" + deleted, (238, 100, 100)
    if status in ("recording", "pending_outcome"):
        return status, (244, 200, 92)
    return (status or "unknown"), (170, 174, 184)


def _render_recovery_panel_pil(
    width: int, *, batch: BatchSession, recovery: dict,
    message: str, message_color_bgr: tuple[int, int, int],
) -> np.ndarray:
    BG = (22, 23, 29)
    HILITE = (44, 48, 60)
    eps = batch.episodes
    n = len(eps)
    idx = max(0, min(recovery.get("index", 0), max(0, n - 1)))
    success, fail, incomplete = batch.outcome_counts()

    f_title = _ui_font(18, bold=True)
    f_row = _ui_font(16)
    f_row_b = _ui_font(16, bold=True)
    f_small = _ui_font(13)

    visible = 11
    if n <= visible:
        start = 0
    else:
        start = max(0, min(idx - visible // 2, n - visible))
    end = min(n, start + visible)

    pad = 22
    top = 16
    row_h = 26
    list_top = top + 34
    height = list_top + (end - start) * row_h + 62

    img = Image.new("RGB", (width, height), BG)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, width, 3], fill=(120, 150, 230))

    # title row
    d.text((pad, top + 14), "RECOVERY MODE", font=f_title, fill=(150, 180, 240), anchor="lm")
    tw = d.textlength("RECOVERY MODE", font=f_title)
    x = pad + int(tw) + 24
    d.text((x, top + 14), f"success {success}   fail {fail}   incomplete {incomplete}   total {success + fail + incomplete}",
           font=f_small, fill=(170, 174, 184), anchor="lm")
    if n:
        d.text((width - pad, top + 14), f"{idx + 1}/{n}", font=f_small,
               fill=(150, 153, 163), anchor="rm")

    confirm = recovery.get("confirm_discard")
    for row, i in enumerate(range(start, end)):
        ep = eps[i]
        y = list_top + row * row_h
        selected = i == idx
        if selected:
            d.rounded_rectangle([pad - 8, y, width - pad + 8, y + row_h - 4],
                                radius=6, fill=HILITE)
            d.text((pad - 2, y + row_h // 2 - 2), "▸", font=f_row_b,
                   fill=(150, 180, 240), anchor="lm")
        eid = ep.get("episode_id", "?")
        d.text((pad + 18, y + row_h // 2 - 2), eid,
               font=f_row_b if selected else f_row,
               fill=(235, 236, 240) if selected else (200, 202, 210), anchor="lm")
        label, color = _episode_outcome_label(ep)
        d.text((pad + 210, y + row_h // 2 - 2), label, font=f_row, fill=color, anchor="lm")
        if selected and confirm == eid:
            d.text((width - pad - 6, y + row_h // 2 - 2),
                   "press d again to DELETE", font=f_small, fill=(255, 140, 90), anchor="rm")

    # message + key hints
    ky = height - 18
    if message:
        d.text((pad, ky - 24), message, font=f_small, fill=_bgr_to_rgb(message_color_bgr),
               anchor="lm")
    d.text((pad, ky), "up/down move    p replay videos    t success    f fail    d discard (x2)    g force-plot    v / esc exit",
           font=f_small, fill=(126, 129, 141), anchor="lm")
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def _render_recovery_panel_cv2(
    width: int, *, batch: BatchSession, recovery: dict,
    message: str, message_color_bgr: tuple[int, int, int],
) -> np.ndarray:
    eps = batch.episodes
    n = len(eps)
    idx = max(0, min(recovery.get("index", 0), max(0, n - 1)))
    visible = 11
    start = 0 if n <= visible else max(0, min(idx - visible // 2, n - visible))
    end = min(n, start + visible)
    h = 50 + (end - start) * 24 + 30
    panel = np.full((h, width, 3), 24, dtype=np.uint8)
    F = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(panel, "RECOVERY MODE  (up/down move  p replay videos  t success  f fail  d discard x2  g force-plot  v exit)",
                (16, 28), F, 0.5, (230, 180, 150), 1, cv2.LINE_AA)
    for row, i in enumerate(range(start, end)):
        ep = eps[i]
        y = 52 + row * 24
        sel = i == idx
        if sel:
            cv2.rectangle(panel, (8, y - 16), (width - 8, y + 4), (60, 48, 44), -1)
        label, color = _episode_outcome_label(ep)
        cv2.putText(panel, ("> " if sel else "  ") + ep.get("episode_id", "?"),
                    (16, y), F, 0.5, (235, 235, 235), 1, cv2.LINE_AA)
        cv2.putText(panel, label, (230, y), F, 0.5, color[::-1], 1, cv2.LINE_AA)
    return panel


def render_viewer_frame(
    camera_preview,
    *,
    recorder: RealSenseEpisodeRecorder,
    feedback: UiFeedback,
    task: str,
    pending_outcome: dict[str, object],
    batch: BatchSession,
    recovery: dict | None = None,
) -> np.ndarray:
    if recovery and recovery.get("active"):
        render = _render_recovery_panel_pil if _HAS_PIL else _render_recovery_panel_cv2
        panel = render(
            camera_preview.shape[1],
            batch=batch,
            recovery=recovery,
            message=feedback.display_message(),
            message_color_bgr=feedback.color,
        )
        return np.vstack([camera_preview, panel])

    success, fail, incomplete = batch.outcome_counts()
    pending_id = str(pending_outcome.get("episode_id")) if pending_outcome else None
    render = _render_panel_pil if _HAS_PIL else _render_panel_cv2
    panel = render(
        camera_preview.shape[1],
        recording=recorder.recording,
        message=feedback.display_message(),
        message_color_bgr=feedback.color,
        robot_summary=feedback.robot_summary,
        success=success,
        fail=fail,
        incomplete=incomplete,
        pending_id=pending_id,
        key_line=_key_hint_line(task, bool(pending_outcome)),
    )
    return np.vstack([camera_preview, panel])


def return_to_start_anchor_after_recording(
    *,
    batch: BatchSession,
    saved_message: str,
    robot_host: str,
    robot_port: int,
    return_duration_s: float,
    feedback: UiFeedback,
) -> None:
    try:
        _t = time.perf_counter()
        if batch.anchor is not None:
            return_message = return_to_specific_anchor(
                anchor=batch.anchor,
                robot_host=robot_host,
                robot_port=robot_port,
                duration_s=return_duration_s,
            )
        else:
            return_message = request_return_anchor(
                robot_host=robot_host,
                robot_port=robot_port,
                duration_s=return_duration_s,
            )
        print(f"[timing] return-to-anchor handshake={time.perf_counter() - _t:.2f}s")
        feedback.set(
            f"{saved_message}; {return_message}",
            color=(0, 255, 255),
            robot_summary="robot: returning to start",
        )
    except Exception as error:
        print(f"[camera-ui] auto return start failed: {error}")
        feedback.set(
            f"{saved_message}; return start failed: {error}",
            color=(0, 0, 255),
            robot_summary="robot: return start failed",
        )


def picture_score_after_recording(
    recorder: RealSenseEpisodeRecorder,
    *,
    saved_message: str,
    episode_dir: Path | None,
    batch: BatchSession,
    robot_host: str,
    robot_port: int,
    return_duration_s: float,
    picture_settle_s: float,
    board_width_cm: float,
    board_height_cm: float,
    pixels_per_cm: float,
    score_shape: str,
    dark_threshold: int,
    min_area: int,
    margin_x: int,
    margin_y: int,
    feedback: UiFeedback,
) -> str:
    if episode_dir is None:
        feedback.set(saved_message, color=(0, 0, 255))
        return saved_message
    if batch.picture_anchor is None:
        feedback.set(
            f"{saved_message}; no picture anchor",
            color=(0, 0, 255),
            robot_summary="robot: picture anchor unset",
        )
        return f"{saved_message}; no picture anchor"

    try:
        move_message = return_to_specific_anchor(
            anchor=batch.picture_anchor,
            robot_host=robot_host,
            robot_port=robot_port,
            duration_s=return_duration_s,
        )
        feedback.set(
            f"{saved_message}; moving to picture anchor",
            color=(0, 255, 255),
            robot_summary=move_message,
        )

        wait_until = time.perf_counter() + return_duration_s + picture_settle_s
        while time.perf_counter() < wait_until:
            recorder.poll_cameras()
            time.sleep(0.02)

        score_message = capture_and_score_whiteboard(
            recorder,
            episode_dir=episode_dir,
            score_shape=score_shape,
            board_width_cm=board_width_cm,
            board_height_cm=board_height_cm,
            pixels_per_cm=pixels_per_cm,
            dark_threshold=dark_threshold,
            min_area=min_area,
            margin_x=margin_x,
            margin_y=margin_y,
        )
        feedback.set(
            f"{saved_message}; {score_message}; clean board then press r",
            color=(0, 255, 0),
            robot_summary="robot: at picture anchor",
        )
        return f"{saved_message}; {score_message}"
    except Exception as error:
        print(f"[camera-ui] whiteboard picture/score failed: {error}")
        feedback.set(
            f"{saved_message}; picture failed: {error}",
            color=(0, 0, 255),
            robot_summary="robot: picture failed",
        )
        return f"{saved_message}; picture failed: {error}"


def _camera_label(cam: str) -> str:
    """Human-facing camera name with its RealSense model: external=D435,
    wrist=D405 (e.g. 'D405 (wrist)')."""
    model = {"external": "D435", "wrist": "D405"}.get(cam)
    return f"{model} ({cam})" if model else cam


def handle_camera_stall(
    recorder: RealSenseEpisodeRecorder,
    *,
    batch: BatchSession,
    robot_host: str,
    robot_port: int,
    return_duration_s: float,
    warn_s: float,
    abort_s: float,
    auto_abort: bool,
    feedback: UiFeedback,
) -> bool:
    """Live frame-loss watchdog. Returns True if the episode was stopped.

    While recording, if any camera has delivered no frame for `warn_s` it flashes
    a warning; if it exceeds `abort_s` and `auto_abort` is set, the in-progress
    episode is STOPPED and KEPT (not deleted): the recording up to the camera loss
    -- both cameras healthy -- is a valid trajectory, saved and marked 'incomplete'
    so the operator can choose to use it or not. The robot returns to the anchor.
    """
    stalls = recorder.seconds_since_last_frame()
    if not stalls:
        return False
    cam, since = max(stalls.items(), key=lambda kv: kv[1])
    if since < warn_s:
        return False

    if auto_abort and since >= abort_s:
        try:
            message, _episode_dir, _episode_id = request_stop_from_robot(
                recorder,
                batch=batch,
                robot_host=robot_host,
                robot_port=robot_port,
                force_incomplete=True,
            )
            return_to_start_anchor_after_recording(
                batch=batch,
                saved_message=message,
                robot_host=robot_host,
                robot_port=robot_port,
                return_duration_s=return_duration_s,
                feedback=feedback,
            )
            warn = (
                f"CAMERA STALL: {_camera_label(cam)} lost after {since:.1f}s -> episode "
                f"KEPT as INCOMPLETE (valid up to the loss); returning to anchor"
            )
            print(f"[camera-ui] {warn}")
            feedback.set(warn, color=(0, 160, 255), robot_summary="robot: returning to start", sticky=True)
        except Exception as error:
            print(f"[camera-ui] camera-stall stop failed: {error}")
            feedback.set(f"stall stop failed: {error}", color=(0, 0, 255))
        return True

    feedback.set(
        f"WARNING: {_camera_label(cam)} camera stalled {since:.1f}s while recording",
        color=(0, 0, 255),
    )
    return False


def _discard_episode_files(batch: BatchSession, ep: dict) -> None:
    """Hard-discard a past episode: delete its files and DROP it from the batch
    so it is no longer counted in any total/success/discard tally or shown in
    recovery navigation."""
    ep_dir = resolve_episode_dir(batch, ep)
    if ep_dir is not None and ep_dir.is_dir():
        shutil.rmtree(ep_dir)
    try:
        batch.episodes.remove(ep)
    except ValueError:
        # The exact dict may not be identical; fall back to matching by id.
        eid = ep.get("episode_id")
        batch.episodes[:] = [e for e in batch.episodes if e.get("episode_id") != eid]
    batch.write_metadata(status="open")


# Full (unmasked) arrow keycodes; values differ by OpenCV GUI backend.
ARROW_UP = (65362, 16777235)    # X11/GTK, Qt
ARROW_DOWN = (65364, 16777237)


def replay_episode_videos(episode_dir: Path) -> str:
    """Replay an episode's external/wrist videos side by side.

    Playback is deliberately camera-only: it never contacts the robot control
    service. Space pauses/resumes and q/Esc closes the replay window. When both
    cameras exist, stop at the shorter file so every displayed pair belongs to
    the same relative point in the episode.
    """
    video_specs = (
        ("D435 external", episode_dir / "external.mp4"),
        ("D405 wrist", episode_dir / "wrist.mp4"),
    )
    missing = [path.name for _label, path in video_specs if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"{episode_dir.name}: missing {', '.join(missing)}"
        )

    captures: list[tuple[str, cv2.VideoCapture]] = []
    try:
        for label, path in video_specs:
            capture = cv2.VideoCapture(str(path))
            if not capture.isOpened():
                capture.release()
                raise RuntimeError(f"could not open {path.name}")
            captures.append((label, capture))

        fps_values = [
            float(capture.get(cv2.CAP_PROP_FPS))
            for _label, capture in captures
            if float(capture.get(cv2.CAP_PROP_FPS)) > 0.0
        ]
        playback_fps = min(fps_values) if fps_values else 30.0
        delay_ms = max(1, int(round(1000.0 / playback_fps)))
        window_name = f"episode replay: {episode_dir.name}"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow(window_name, 1280, 520)

        paused = False
        frame_index = 0
        combined: np.ndarray | None = None
        while True:
            if not paused:
                panels: list[np.ndarray] = []
                for label, capture in captures:
                    ok, frame = capture.read()
                    if not ok or frame is None:
                        panels = []
                        break
                    panel = frame.copy()
                    cv2.rectangle(panel, (0, 0), (panel.shape[1], 34), (0, 0, 0), -1)
                    cv2.putText(
                        panel,
                        f"{label}  frame {frame_index}",
                        (10, 24),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.62,
                        (255, 255, 255),
                        2,
                        cv2.LINE_AA,
                    )
                    panels.append(panel)
                if not panels:
                    break
                height = min(panel.shape[0] for panel in panels)
                resized = []
                for panel in panels:
                    width = round(panel.shape[1] * height / panel.shape[0])
                    resized.append(
                        cv2.resize(panel, (width, height), interpolation=cv2.INTER_AREA)
                    )
                combined = np.hstack(resized)
                frame_index += 1

            assert combined is not None
            display = combined.copy()
            hint = "PAUSED - Space resume, q/Esc close" if paused else "Space pause, q/Esc close"
            cv2.rectangle(
                display,
                (0, display.shape[0] - 30),
                (display.shape[1], display.shape[0]),
                (0, 0, 0),
                -1,
            )
            cv2.putText(
                display,
                hint,
                (10, display.shape[0] - 9),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 220, 255) if paused else (210, 210, 210),
                1,
                cv2.LINE_AA,
            )
            cv2.imshow(window_name, display)
            key = cv2.waitKey(50 if paused else delay_ms) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == 32:
                paused = not paused

        duration_s = frame_index / max(playback_fps, 1e-6)
        return (
            f"replayed {episode_dir.name}: {frame_index} paired frames "
            f"({duration_s:.1f}s at {playback_fps:.1f} fps)"
        )
    finally:
        for _label, capture in captures:
            capture.release()
        try:
            cv2.destroyWindow(f"episode replay: {episode_dir.name}")
        except cv2.error:
            pass


def handle_recovery_keys(
    key: int, *, key_ex: int = -1, recovery: dict, batch: BatchSession, feedback: UiFeedback
) -> None:
    """Key handling while in recovery mode. Never quits the app."""
    eps = batch.episodes
    n = len(eps)
    if key in (ord("v"), ord("q"), 27):
        recovery["active"] = False
        recovery["confirm_discard"] = None
        feedback.set("exited recovery mode", color=(0, 200, 255),
                     robot_summary="robot: ready")
        return
    if n == 0:
        feedback.set("no episodes to review", color=(0, 0, 255))
        return

    idx = max(0, min(recovery.get("index", 0), n - 1))
    if key == ord("j") or key_ex in ARROW_DOWN:
        idx = min(n - 1, idx + 1)
        recovery["confirm_discard"] = None
    elif key == ord("k") or key_ex in ARROW_UP:
        idx = max(0, idx - 1)
        recovery["confirm_discard"] = None
    elif key in (ord("t"), ord("f")):
        ep = eps[idx]
        success = key == ord("t")
        try:
            batch.mark_episode_outcome(episode_id=ep["episode_id"], success=success)
            feedback.set(
                f"{ep['episode_id']} -> {'success' if success else 'fail'}",
                color=(0, 255, 0) if success else (0, 220, 255),
            )
        except Exception as error:
            feedback.set(f"change failed: {error}", color=(0, 0, 255))
        recovery["confirm_discard"] = None
    elif key == ord("d"):
        ep = eps[idx]
        eid = ep["episode_id"]
        if recovery.get("confirm_discard") == eid:
            try:
                _discard_episode_files(batch, ep)
                feedback.set(f"{eid} DELETED (removed from batch, no longer counted)", color=(0, 140, 255))
            except Exception as error:
                feedback.set(f"discard failed: {error}", color=(0, 0, 255))
            recovery["confirm_discard"] = None
            # The list shrank; keep the cursor in range (and exit if now empty).
            n = len(batch.episodes)
            if n == 0:
                recovery["active"] = False
            idx = max(0, min(idx, n - 1))
        else:
            recovery["confirm_discard"] = eid
            feedback.set(f"press d again to DELETE {eid}", color=(0, 140, 255))
    elif key == ord("g"):
        ep = eps[idx]
        ep_dir = resolve_episode_dir(batch, ep)
        if ep_dir is None:
            feedback.set(f"{ep.get('episode_id', '?')}: episode dir not found", color=(0, 0, 255))
        else:
            try:
                image, summary = render_force_profile(ep_dir)
                if image is None:
                    feedback.set(summary, color=(0, 0, 255))
                else:
                    cv2.imshow("force profile", image)
                    cv2.waitKey(1)
                    feedback.set(f"{summary}  (saved force_profile.png)", color=(0, 255, 0))
            except Exception as error:
                print(f"[camera-ui] force profile failed: {error}")
                feedback.set(f"force profile failed: {error}", color=(0, 0, 255))
        recovery["confirm_discard"] = None
    elif key == ord("p"):
        ep = eps[idx]
        ep_dir = resolve_episode_dir(batch, ep)
        if ep_dir is None:
            feedback.set(f"{ep.get('episode_id', '?')}: episode dir not found", color=(0, 0, 255))
        else:
            try:
                feedback.set(
                    f"replaying {ep.get('episode_id', ep_dir.name)} videos",
                    color=(0, 200, 255),
                )
                message = replay_episode_videos(ep_dir)
                print(f"[camera-ui] {message}")
                feedback.set(message, color=(0, 255, 0))
            except Exception as error:
                print(f"[camera-ui] video replay failed: {error}")
                feedback.set(f"video replay failed: {error}", color=(0, 0, 255))
        recovery["confirm_discard"] = None
    recovery["index"] = idx


def episode_max_force(episode_dir: Path) -> float | None:
    """Return the max raw sensor force magnitude |F| (N) over the episode, or
    None if robot_control.csv / the force columns are missing.

    Uses raw Fx/Fy/Fz (not the wire-compensated columns) so the software limit is
    on the same quantity as the hardware force limit that stops the robot.
    """
    csv_path = episode_dir / "robot_control.csv"
    if not csv_path.exists():
        return None
    max_mag: float | None = None
    try:
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            fields = reader.fieldnames or []
            if not all(c in fields for c in ("Fx_N", "Fy_N", "Fz_N")):
                return None
            for row in reader:
                try:
                    fx = float(row["Fx_N"]); fy = float(row["Fy_N"]); fz = float(row["Fz_N"])
                except (TypeError, ValueError):
                    continue
                mag = math.sqrt(fx * fx + fy * fy + fz * fz)
                if max_mag is None or mag > max_mag:
                    max_mag = mag
    except OSError:
        return None
    return max_mag


def resolve_episode_dir(batch: BatchSession, episode: dict) -> Path | None:
    """Return the episode's directory at its CURRENT on-disk location.

    The episode_dir stored in batch_metadata.json is an absolute path recorded
    when the episode was created, so it goes stale if the batch folder is renamed
    or moved (e.g. batch_20260731-174550 -> hexkey_insert). Reconstruct from the
    live batch dir + episode_id first, and only fall back to the stored path.
    """
    episode_id = str(episode.get("episode_id", ""))
    if batch.batch_dir is not None and episode_id:
        candidate = batch.batch_dir / episode_id
        if candidate.is_dir():
            return candidate
    stored = episode.get("episode_dir")
    if stored:
        stored_path = Path(str(stored))
        if stored_path.is_dir():
            return stored_path
    return None


def render_force_profile(episode_dir: Path) -> tuple[np.ndarray | None, str]:
    """Load robot_control.csv from a recorded episode, compute contact-force
    stats, render a force-over-time figure, save it as force_profile.png next to
    the CSV, and return (BGR image for cv2 display, one-line summary).

    Uses the wire-compensated force columns when present (the true contact force);
    otherwise the raw Fx/Fy/Fz. matplotlib is imported lazily so it is only a
    dependency when this view is actually used.
    """
    csv_path = episode_dir / "robot_control.csv"
    if not csv_path.is_file():
        return None, f"no robot_control.csv in {episode_dir.name}"

    t: list[float] = []
    fx: list[float] = []
    fy: list[float] = []
    fz: list[float] = []
    cfx: list[float] = []
    cfy: list[float] = []
    cfz: list[float] = []
    with csv_path.open(newline="") as fh:
        for row in csv.DictReader(fh):
            try:
                t.append(float(row["t_perf_ns"]))
                fx.append(float(row["Fx_N"]))
                fy.append(float(row["Fy_N"]))
                fz.append(float(row["Fz_N"]))
            except (KeyError, ValueError):
                continue
            try:
                cfx.append(float(row["corrected_Fx_N"]))
                cfy.append(float(row["corrected_Fy_N"]))
                cfz.append(float(row["corrected_Fz_N"]))
            except (KeyError, ValueError):
                pass
    if len(t) < 2:
        return None, f"{episode_dir.name}: too few force rows"

    tt = np.asarray(t, dtype=float)
    tt = (tt - tt[0]) / 1e9
    fxa, fya, fza = np.asarray(fx), np.asarray(fy), np.asarray(fz)
    use_corr = len(cfx) == len(fx)
    if use_corr:
        cx, cy, cz = np.asarray(cfx), np.asarray(cfy), np.asarray(cfz)
    else:
        cx, cy, cz = fxa, fya, fza
    mag = np.sqrt(cx * cx + cy * cy + cz * cz)

    baseline = float(np.percentile(mag, 10))
    contact_thr = baseline + 2.0
    contact = mag[mag > contact_thr]
    mean_contact = float(contact.mean()) if contact.size else float("nan")
    stats = {
        "duration": float(tt[-1]),
        "n": int(mag.size),
        "max": float(mag.max()),
        "t_max": float(tt[int(np.argmax(mag))]),
        "mean_all": float(mag.mean()),
        "mean_contact": mean_contact,
        "std": float(mag.std()),
        "median": float(np.median(mag)),
        "baseline": baseline,
        "contact_thr": contact_thr,
        "contact_pct": 100.0 * contact.size / mag.size,
        "fz_push": float(cz.min()),
    }
    summary = (
        f"{episode_dir.name}: max {stats['max']:.1f}N | mean_contact {mean_contact:.1f}N | "
        f"std {stats['std']:.1f}N | contact {stats['contact_pct']:.0f}%"
    )

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    fig, ax = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    lbl = "corrected" if use_corr else "raw"
    ax[0].plot(tt, cx, lw=0.6, label="Fx")
    ax[0].plot(tt, cy, lw=0.6, label="Fy")
    ax[0].plot(tt, cz, lw=0.6, label="Fz")
    ax[0].set_title(f"{episode_dir.name} force components ({lbl})")
    ax[0].set_ylabel("N")
    ax[0].legend(loc="upper right")
    ax[0].grid(alpha=0.3)
    ax[1].plot(tt, mag, lw=0.8, color="crimson", label="|F|")
    ax[1].axhline(mean_contact, ls="--", color="crimson", alpha=0.6, label=f"mean_contact {mean_contact:.1f}N")
    ax[1].axhline(contact_thr, ls=":", color="gray", alpha=0.7, label=f"contact thr {contact_thr:.1f}N")
    ax[1].set_title("Force magnitude |F|")
    ax[1].set_ylabel("N")
    ax[1].set_xlabel("time (s)")
    ax[1].legend(loc="upper right")
    ax[1].grid(alpha=0.3)
    txt = (
        f"duration {stats['duration']:.1f}s   samples {stats['n']}\n"
        f"MAX {stats['max']:.1f} N @ {stats['t_max']:.1f}s     mean(contact) {mean_contact:.1f} N\n"
        f"mean(all) {stats['mean_all']:.1f} N   std {stats['std']:.1f} N   median {stats['median']:.1f} N\n"
        f"baseline {stats['baseline']:.1f} N   in-contact {stats['contact_pct']:.0f}%   Fz max push {stats['fz_push']:.1f} N"
    )
    fig.text(0.01, 0.005, txt, fontsize=9, family="monospace", va="bottom")
    fig.tight_layout(rect=(0, 0.09, 1, 1))

    try:
        fig.savefig(episode_dir / "force_profile.png", dpi=100)
    except Exception as error:  # noqa: BLE001 - saving is best-effort
        print(f"[camera-ui] could not save force_profile.png: {error}")
    canvas = FigureCanvasAgg(fig)
    canvas.draw()
    image = cv2.cvtColor(np.asarray(canvas.buffer_rgba()), cv2.COLOR_RGBA2BGR)
    plt.close(fig)
    return image, summary


def service_preview(
    recorder: RealSenseEpisodeRecorder,
    *,
    batch: BatchSession,
    robot_host: str,
    robot_port: int,
    return_duration_s: float,
    camera_stall_warn_s: float,
    camera_stall_abort_s: float,
    camera_auto_abort: bool,
    task: str,
    picture_settle_s: float,
    board_width_cm: float,
    board_height_cm: float,
    pixels_per_cm: float,
    score_shape: str,
    dark_threshold: int,
    min_area: int,
    margin_x: int,
    margin_y: int,
    pending_outcome: dict[str, object],
    auto_success: dict[str, bool],
    feedback: UiFeedback,
    recovery: dict | None = None,
    force_stats: bool = False,
    force_stats_threshold: float = 1.5,
    force_fail_limit: float = 50.0,
) -> bool:
    if recovery is None:
        recovery = {"active": False, "index": 0, "confirm_discard": None}
    # Frames are drained + written by the background polling thread; the UI loop
    # only reads the latest preview. Do NOT poll here too (double-writing during
    # recording overloads the encoder and freezes the UI).
    handle_camera_stall(
        recorder,
        batch=batch,
        robot_host=robot_host,
        robot_port=robot_port,
        return_duration_s=return_duration_s,
        warn_s=camera_stall_warn_s,
        abort_s=camera_stall_abort_s,
        auto_abort=camera_auto_abort,
        feedback=feedback,
    )
    preview = recorder.preview()
    viewer_frame = render_viewer_frame(
        preview,
        recorder=recorder,
        feedback=feedback,
        task=task,
        pending_outcome=pending_outcome,
        batch=batch,
        recovery=recovery,
    )
    cv2.imshow("camera recorder server", viewer_frame)

    # waitKeyEx keeps the full keycode (arrow keys) which & 0xFF would mangle
    # differently per GUI backend; key stays the masked value for ASCII handlers.
    key_ex = cv2.waitKeyEx(1)
    if key_ex == -1:
        return True
    key = key_ex & 0xFF
    # A key press dismisses a sticky message (e.g. camera-stall auto-discard);
    # the command's own feedback, if any, then takes over.
    feedback.sticky = False
    if recovery.get("active"):
        handle_recovery_keys(key, key_ex=key_ex, recovery=recovery, batch=batch, feedback=feedback)
        return True
    if key in (ord("q"), 27):
        return False
    if key == ord("v"):
        recovery["active"] = True
        recovery["index"] = len(batch.episodes) - 1 if batch.episodes else 0
        recovery["confirm_discard"] = None
        feedback.set(
            "recovery mode: up/down select, p replay videos, t/f change, d discard, g force-plot, v exit",
            color=(0, 200, 255),
        )
        return True
    if key == ord("g"):
        # Plot the force-over-time profile of the most recent episode (the one
        # awaiting t/f if any, else the last recorded) with contact-force stats.
        ep_dir = None
        if batch.episodes:
            ep_dir = resolve_episode_dir(batch, batch.episodes[-1])
        if ep_dir is None:
            feedback.set("no recorded episode to plot yet", color=(0, 0, 255))
            return True
        try:
            image, summary = render_force_profile(ep_dir)
            if image is None:
                feedback.set(summary, color=(0, 0, 255))
            else:
                cv2.imshow("force profile", image)
                cv2.waitKey(1)
                feedback.set(f"{summary}  (saved force_profile.png)", color=(0, 255, 0))
        except Exception as error:
            print(f"[camera-ui] force profile failed: {error}")
            feedback.set(f"force profile failed: {error}", color=(0, 0, 255))
        return True
    if key in (ord("t"), ord("f")):
        if not pending_outcome:
            feedback.set("no pending episode", color=(0, 0, 255))
            return True
        success = key == ord("t")
        episode_id = str(pending_outcome["episode_id"])
        try:
            batch.mark_episode_outcome(episode_id=episode_id, success=success)
            outcome = "success" if success else "fail"
            feedback.set(
                f"{episode_id} marked {outcome}",
                color=(0, 255, 0) if success else (0, 220, 255),
                robot_summary="robot: ready at start",
            )
            pending_outcome.clear()
        except Exception as error:
            print(f"[camera-ui] outcome mark failed: {error}")
            feedback.set(f"outcome failed: {error}", color=(0, 0, 255))
        return True
    if key == ord("l"):
        auto_success["on"] = not auto_success.get("on", False)
        # If an episode is already waiting for t/f when the mode turns on,
        # resolve it as success right away so nothing stays pending.
        if auto_success["on"] and pending_outcome:
            episode_id = str(pending_outcome.get("episode_id", ""))
            try:
                batch.mark_episode_outcome(episode_id=episode_id, success=True)
                pending_outcome.clear()
            except Exception as error:
                print(f"[camera-ui] auto success mark failed: {error}")
        state = "ON (episodes auto-marked SUCCESS)" if auto_success["on"] else "OFF (ask t/f again)"
        feedback.set(
            f"auto-success mode {state}",
            color=(0, 255, 0) if auto_success["on"] else (0, 200, 255),
        )
        return True
    if key == ord("s"):
        if pending_outcome:
            feedback.set("press t/f before starting next episode", color=(0, 0, 255))
            return True
        try:
            message = request_start_from_robot(
                recorder,
                batch=batch,
                robot_host=robot_host,
                robot_port=robot_port,
            )
            feedback.set(message, color=(0, 255, 255), robot_summary="robot: recording")
        except Exception as error:
            print(f"[camera-ui] start request failed: {error}")
            feedback.set(f"start failed: {error}", color=(0, 0, 255))
    elif key == ord("e"):
        try:
            message, episode_dir, episode_id = request_stop_from_robot(
                recorder,
                batch=batch,
                robot_host=robot_host,
                robot_port=robot_port,
                force_stats=force_stats,
                force_stats_threshold=force_stats_threshold,
            )
            if episode_id is None:
                feedback.set(message, color=(0, 0, 255))
                return True
            if is_draw_task(task):
                final_message = picture_score_after_recording(
                    recorder,
                    saved_message=message,
                    episode_dir=episode_dir,
                    batch=batch,
                    robot_host=robot_host,
                    robot_port=robot_port,
                    return_duration_s=return_duration_s,
                    picture_settle_s=picture_settle_s,
                    board_width_cm=board_width_cm,
                    board_height_cm=board_height_cm,
                    pixels_per_cm=pixels_per_cm,
                    score_shape=score_shape,
                    dark_threshold=dark_threshold,
                    min_area=min_area,
                    margin_x=margin_x,
                    margin_y=margin_y,
                    feedback=feedback,
                )
            else:
                return_to_start_anchor_after_recording(
                    batch=batch,
                    saved_message=message,
                    robot_host=robot_host,
                    robot_port=robot_port,
                    return_duration_s=return_duration_s,
                    feedback=feedback,
                )
                final_message = message
            pending_outcome.clear()
            pending_outcome.update(
                {
                    "episode_id": episode_id,
                    "episode_dir": "" if episode_dir is None else str(episode_dir),
                }
            )
            robot_hint = (
                "robot: at picture anchor; press r when board is clean"
                if is_draw_task(task)
                else "robot: ready at start"
            )
            # Software force cap: if the episode ever exceeded the limit, force it
            # to FAIL regardless of auto-success / manual outcome (bad data).
            force_over = None
            if force_fail_limit and force_fail_limit > 0 and episode_dir is not None:
                mf = episode_max_force(Path(episode_dir))
                if mf is not None and mf > force_fail_limit:
                    force_over = mf
            if force_over is not None:
                batch.mark_episode_outcome(episode_id=episode_id, success=False)
                pending_outcome.clear()
                feedback.set(
                    f"{final_message}; FORCE {force_over:.1f}N > {force_fail_limit:.0f}N -> auto FAIL",
                    color=(0, 0, 255),
                    robot_summary=robot_hint,
                )
            elif auto_success.get("on"):
                # l-mode: skip the t/f prompt, record success automatically.
                batch.mark_episode_outcome(episode_id=episode_id, success=True)
                pending_outcome.clear()
                feedback.set(
                    f"{final_message}; auto-marked SUCCESS (l-mode)",
                    color=(0, 255, 0),
                    robot_summary=robot_hint,
                )
            else:
                feedback.set(
                    f"{final_message}; press t=success or f=fail",
                    color=(0, 255, 255),
                    robot_summary=(
                        "robot: at picture anchor; press r when board is clean"
                        if is_draw_task(task)
                        else "robot: waiting for outcome"
                    ),
                )
        except Exception as error:
            print(f"[camera-ui] stop request failed: {error}")
            feedback.set(f"stop failed: {error}", color=(0, 0, 255))
    elif key == ord("d"):
        try:
            message, episode_dir = request_discard_from_robot(
                recorder,
                batch=batch,
                robot_host=robot_host,
                robot_port=robot_port,
            )
            return_to_start_anchor_after_recording(
                batch=batch,
                saved_message=message,
                robot_host=robot_host,
                robot_port=robot_port,
                return_duration_s=return_duration_s,
                feedback=feedback,
            )
        except Exception as error:
            print(f"[camera-ui] discard request failed: {error}")
            feedback.set(f"discard failed: {error}", color=(0, 0, 255))
    elif key == ord("p") and is_draw_task(task):
        try:
            _summary, anchor = request_set_anchor(robot_host=robot_host, robot_port=robot_port)
            overwrote_existing = batch.picture_anchor is not None
            batch.set_picture_anchor(anchor)
            feedback.set(
                "picture anchor overwritten" if overwrote_existing else "picture anchor saved",
                color=(0, 255, 0),
                picture_anchor_summary=picture_anchor_summary(anchor),
                robot_summary="robot: picture anchor set",
            )
        except Exception as error:
            print(f"[camera-ui] set picture anchor failed: {error}")
            feedback.set(f"picture anchor failed: {error}", color=(0, 0, 255))
    elif key == ord("a"):
        if batch.anchor_locked():
            message = "start anchor locked: batch already has data"
            print(f"[camera-ui] {message}")
            feedback.set(
                message,
                color=(0, 0, 255),
                anchor_summary=anchor_summary(batch.anchor) if batch.anchor is not None else None,
            )
        else:
            try:
                summary, anchor = request_set_anchor(robot_host=robot_host, robot_port=robot_port)
                batch.set_anchor(anchor)
                feedback.set(
                    "start anchor saved",
                    color=(0, 255, 0),
                    anchor_summary=summary,
                    robot_summary="robot: anchor set",
                )
            except Exception as error:
                print(f"[camera-ui] set anchor failed: {error}")
                feedback.set(f"anchor failed: {error}", color=(0, 0, 255))
    elif key == ord("r"):
        if batch.anchor is None:
            feedback.set("start anchor unset", color=(0, 0, 255))
        else:
            try:
                message = return_to_specific_anchor(
                    anchor=batch.anchor,
                    robot_host=robot_host,
                    robot_port=robot_port,
                    duration_s=return_duration_s,
                )
                feedback.set(
                    f"returning to start anchor; {message}",
                    color=(0, 255, 255),
                    robot_summary="robot: returning to start",
                )
            except Exception as error:
                print(f"[camera-ui] return start failed: {error}")
                feedback.set(f"return start failed: {error}", color=(0, 0, 255))
    elif key == ord("c"):
        try:
            message = request_cancel_return(robot_host=robot_host, robot_port=robot_port)
            feedback.set(message, color=(0, 255, 255), robot_summary="robot: ready")
        except Exception as error:
            print(f"[camera-ui] cancel return failed: {error}")
            feedback.set(f"cancel failed: {error}", color=(0, 0, 255))
    return True


def main() -> None:
    args = parse_args()
    args.task = normalize_task(args.task)
    score_shape = score_shape_for_task(args.task) if is_draw_task(args.task) else ""

    if args.list:
        devices = RealSenseEpisodeRecorder.list_devices()
        print(f"RealSense devices: {len(devices)}")
        for device in devices:
            print(
                f"  {device['name']} serial={device['serial']} "
                f"firmware={device['firmware']} usb={device['usb_type']}"
            )
        return

    recorder = RealSenseEpisodeRecorder(
        dataset_root=args.dataset_root,
        external_serial=args.external_serial,
        wrist_serial=args.wrist_serial,
        enable_wrist=not args.no_wrist,
    )
    # Drain frames on a dedicated thread so the RealSense pipeline never stalls
    # while the UI loop is blocked (anchor return, picture capture, robot
    # handshakes). Without this the pipeline queue overflows and the stream
    # freezes. close() stops this thread.
    recorder.start_background_polling()
    feedback = UiFeedback()
    pending_outcome: dict[str, object] = {}
    auto_success: dict[str, bool] = {"on": False}
    recovery: dict = {"active": False, "index": 0, "confirm_discard": None}
    batch = BatchSession(dataset_root=args.dataset_root)
    batch.task = args.task
    batch.start(resume_batch=args.resume_batch)
    # A resumed batch may supply the task when the CLI omitted it; adopt it so
    # the draw-task key handling (e -> picture anchor + scoring) is restored.
    if not args.task and batch.task:
        args.task = normalize_task(batch.task)
        score_shape = score_shape_for_task(args.task) if is_draw_task(args.task) else ""
        print(f"Resumed task from batch metadata: {args.task}")
    if batch.anchor is not None:
        feedback.anchor_summary = anchor_summary(batch.anchor)
    if batch.picture_anchor is not None:
        feedback.picture_anchor_summary = picture_anchor_summary(batch.picture_anchor)

    cv2.namedWindow("camera recorder server", cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow("camera recorder server", 1280, 598)

    print(f"Batch: {batch.batch_dir}")
    if args.resume_batch is not None:
        print(f"Resumed batch with next episode index {batch.episode_counter + 1}")
    print(
        f"Robot recording handshake target: "
        f"{args.robot_host}:{args.robot_port}"
    )
    print(f"Enabled cameras: {', '.join(recorder.enabled_camera_labels())}")
    print(
        "Local keys: a=set anchor, c=cancel return, s=start episode, "
        "e=save+return then t/f outcome, d=discard/delete+return, "
        "l=toggle auto-success (stop asking t/f), "
        "v=review episodes (p=replay selected videos), "
        "g=force-over-time plot + stats of last episode, q/ESC=quit"
    )
    if is_draw_task(args.task):
        print(
            f"Draw task enabled ({score_shape} scoring): "
            "p=set picture anchor, a=set start anchor, "
            "e=stop, score whiteboard, return start, then t/f outcome; "
            "d=discard/delete and return start; r=return to start anchor"
        )

    if batch.anchor is not None:
        try:
            summary = request_load_anchor(
                robot_host=args.robot_host,
                robot_port=args.robot_port,
                anchor=batch.anchor,
            )
            feedback.set(
                "anchor loaded from batch",
                color=(0, 255, 0),
                anchor_summary=summary,
                robot_summary="robot: anchor loaded",
            )
        except Exception as error:
            print(f"[camera-ui] load saved anchor failed: {error}")
            feedback.set(
                f"anchor load failed: {error}",
                color=(0, 0, 255),
                robot_summary="robot: anchor unknown",
            )

    try:
        while True:
            if not service_preview(
                recorder,
                batch=batch,
                robot_host=args.robot_host,
                robot_port=args.robot_port,
                return_duration_s=args.return_duration,
                camera_stall_warn_s=args.camera_stall_warn_s,
                camera_stall_abort_s=args.camera_stall_abort_s,
                camera_auto_abort=not args.no_camera_auto_abort,
                task=args.task,
                picture_settle_s=args.picture_settle_s,
                board_width_cm=args.board_width_cm,
                board_height_cm=args.board_height_cm,
                pixels_per_cm=args.pixels_per_cm,
                score_shape=score_shape,
                dark_threshold=args.circle_dark_threshold,
                min_area=args.circle_min_area,
                margin_x=args.circle_margin_x,
                margin_y=args.circle_margin_y,
                pending_outcome=pending_outcome,
                auto_success=auto_success,
                feedback=feedback,
                recovery=recovery,
                force_stats=args.force_stats,
                force_stats_threshold=args.force_stats_threshold,
                force_fail_limit=args.force_fail_limit,
            ):
                break
    finally:
        if recorder.recording:
            try:
                request_stop_from_robot(
                    recorder,
                    batch=batch,
                    robot_host=args.robot_host,
                    robot_port=args.robot_port,
                    force_stats=args.force_stats,
                    force_stats_threshold=args.force_stats_threshold,
                )
            except Exception as error:
                print(f"[camera-ui] stop during shutdown failed: {error}")
                recorder.stop()
        batch.write_metadata(status="closed")
        recorder.close()


if __name__ == "__main__":
    main()
