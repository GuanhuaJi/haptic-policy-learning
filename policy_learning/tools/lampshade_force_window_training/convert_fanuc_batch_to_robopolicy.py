#!/usr/bin/env python3
"""Convert recorded FANUC camera/robot batches into robopolicy small-files data."""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import h5py
import numpy as np

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover - optional CLI nicety
    tqdm = None


CAMERAS = ("external", "wrist")


def action_rotation_mode(action_mode: str, rotation_encoding: str = "quat") -> str:
    suffix = "quaternion" if rotation_encoding == "quat" else "yaw_deg_scalar"
    if action_mode == "absolute":
        return f"absolute_target_yaw_{suffix}"
    if action_mode == "delta":
        return f"delta_yaw_from_previous_kept_command_{suffix}"
    return "unknown"


def state_rotation_mode(action_mode: str, rotation_encoding: str = "quat", state_command_mode: str = "previous") -> str:
    suffix = "quaternion" if rotation_encoding == "quat" else "yaw_deg_scalar"
    if state_command_mode == "previous":
        return f"previous_kept_command_yaw_{suffix}"
    if action_mode == "absolute":
        return f"target_yaw_{suffix}"
    if action_mode == "delta":
        return f"previous_kept_command_yaw_{suffix}"
    return "unknown"


@dataclass
class EpisodeArrays:
    episode_id: str
    timestamps: np.ndarray
    actions: np.ndarray
    eef_pos: np.ndarray
    eef_quat: np.ndarray
    gripper_qpos: np.ndarray
    joint_pos: np.ndarray
    frame_indices: dict[str, np.ndarray]
    source_episode_dir: Path
    trim_start_perf_ns: int
    trim_stop_perf_ns: int
    force_window: np.ndarray | None = None
    has_gripper: bool = False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert a FANUC85_Control dataset/batch_* directory into the "
            "small-files format consumed by robopolicy."
        )
    )
    parser.add_argument("batch_dir", type=Path, nargs="+", help="recorded batch directory or directories")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("/home/msc/Desktop/robopolicy/data/fanuc_haptic"),
        help="output small-files dataset root",
    )
    parser.add_argument("--task-slug", default="fanuc_haptic", help="task folder name")
    parser.add_argument("--task", default="fanuc haptic demonstration", help="task text")
    parser.add_argument("--hz", type=float, default=30.0, help="aligned training rate")
    parser.add_argument("--image-size", type=int, default=256, help="output square image size")
    parser.add_argument(
        "--time-base",
        choices=("grid", "video"),
        default="grid",
        help=(
            "grid builds a uniform --hz time grid; video uses actual frames from "
            "--master-camera as the sample timestamps."
        ),
    )
    parser.add_argument(
        "--master-camera",
        choices=CAMERAS,
        default="external",
        help="camera whose frame timestamps define samples when --time-base video",
    )
    parser.add_argument(
        "--state-match",
        choices=("latest", "nearest"),
        default="latest",
        help="how to match robot state/action rows to sample timestamps",
    )
    parser.add_argument(
        "--video-match",
        choices=("latest", "nearest"),
        default="latest",
        help="how to match non-master video frames to sample timestamps",
    )
    parser.add_argument(
        "--downsample-stride",
        type=int,
        default=1,
        help="keep every Nth aligned sample after optional distance filtering",
    )
    parser.add_argument(
        "--action-mode",
        choices=("absolute", "delta"),
        default="absolute",
        help=(
            "absolute stores target pose actions; delta stores target position "
            "minus current position and target yaw minus previous kept command yaw"
        ),
    )
    parser.add_argument(
        "--state-command-mode", choices=("previous", "legacy"), default="previous",
        help="previous: state contains previous final-sample yaw/gripper commands; legacy reproduces same-step absolute labels",
    )
    parser.add_argument(
        "--initial-yaw-deg", type=float, default=None,
        help="initial commanded yaw when no earlier sent command exists; otherwise read episode/batch anchor.json",
    )
    parser.add_argument(
        "--distance-threshold-m",
        type=float,
        default=0.005,
        help=(
            "post-alignment filter distance; keep a sample only after current "
            "EEF position moves at least this distance from the last kept sample. "
            "Use 0 to disable distance filtering."
        ),
    )
    parser.add_argument(
        "--rotation-encoding",
        choices=("quat", "yaw"),
        default="quat",
        help=(
            "rotation representation for actions and state. 'quat' (default) stores the "
            "z-axis quaternion (xyzw, 4 dims -> action 7D, state 9D). 'yaw' stores the "
            "raw yaw angle in degrees as a single scalar (action 4D [x,y,z,yaw_deg], "
            "state 6D) - appropriate for this rig where rotation is z-axis only and "
            "stays far from the +-180deg wrap. Deployment must be launched with the "
            "matching policy_client.py --rotation-encoding."
        ),
    )
    parser.add_argument(
        "--rotation-threshold-deg",
        type=float,
        default=10.0,
        help=(
            "post-alignment filter rotation; keep a sample when target yaw changes "
            "at least this many degrees from the last kept sample. Use 0 to disable "
            "rotation filtering."
        ),
    )
    parser.add_argument(
        "--include-idle",
        action="store_true",
        help="keep the whole recording instead of trimming to cmd_sent==1 rows",
    )
    parser.add_argument(
        "--no-force",
        action="store_true",
        help="disable force/torque window extraction (default: extract force windows)",
    )
    parser.add_argument(
        "--force-window",
        type=int,
        default=64,
        help=(
            "number of raw force samples (W_f) per causal history window stored at "
            "each kept sample. At ~125Hz, 64 samples ~= 0.5s of force history."
        ),
    )
    parser.add_argument(
        "--force-gate-threshold",
        type=float,
        default=0.0,
        help=(
            "If > 0, do FORCE-GATED resampling: samples with |F| >= this (N) are always "
            "kept (firm contact, original cadence -> force preserved); samples with |F| < this "
            "are distance/rotation resampled (--distance-threshold-m / --rotation-threshold-deg). "
            "0 disables (normal uniform/resampling behavior)."
        ),
    )
    parser.add_argument(
        "--force-columns",
        type=str,
        default=",".join(DEFAULT_FORCE_COLUMNS),
        help=(
            "comma-separated robot_control.csv columns forming the wrench vector "
            "(default: gravity-corrected force + torque)."
        ),
    )
    parser.add_argument(
        "--max-episodes",
        type=int,
        default=None,
        help="optional limit: convert only the first N successful episodes after metadata filtering",
    )
    parser.add_argument(
        "--episode-selection",
        choices=("sequential", "random"),
        default="sequential",
        help="how to choose episodes when --max-episodes is set",
    )
    parser.add_argument(
        "--episode-seed",
        type=int,
        default=0,
        help="random seed used when --episode-selection random",
    )
    parser.add_argument(
        "--force-constant-yaw",
        type=float,
        default=None,
        metavar="DEG",
        help=(
            "override the recorded target_yaw_deg with a single constant (degrees) "
            "for every sample of every episode. Use this to salvage data collected "
            "with the gripper physically locked (e.g. --orient-aim) where "
            "target_yaw_deg logged the un-executed pen yaw and so swings even though "
            "the gripper never rotated. Set DEG to the yaw you will lock at deploy "
            "time so training and deployment rotations match."
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="delete existing output directory before conversion",
    )
    parser.add_argument(
        "--config-out",
        type=Path,
        default=Path("/home/msc/Desktop/robopolicy/src/policies/config/fanuc_haptic_1s.json"),
        help="write a robopolicy run config matching this dataset",
    )
    return parser.parse_args()


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_float_column(rows: list[dict[str, str]], name: str) -> np.ndarray:
    return np.asarray([float(row[name]) for row in rows], dtype=np.float64)


def load_int_column(rows: list[dict[str, str]], name: str) -> np.ndarray:
    return np.asarray([int(float(row[name])) for row in rows], dtype=np.int64)


def latest_indices(source_t: np.ndarray, query_t: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(source_t, query_t, side="right") - 1
    return np.clip(idx, 0, len(source_t) - 1).astype(np.int64)


def nearest_indices(source_t: np.ndarray, query_t: np.ndarray) -> np.ndarray:
    right = np.searchsorted(source_t, query_t, side="left")
    right = np.clip(right, 0, len(source_t) - 1)
    left = np.clip(right - 1, 0, len(source_t) - 1)
    choose_right = np.abs(source_t[right] - query_t) < np.abs(query_t - source_t[left])
    return np.where(choose_right, right, left).astype(np.int64)


def match_indices(source_t: np.ndarray, query_t: np.ndarray, mode: str) -> np.ndarray:
    if mode == "latest":
        return latest_indices(source_t, query_t)
    if mode == "nearest":
        return nearest_indices(source_t, query_t)
    raise ValueError(f"unsupported match mode={mode!r}")


DEFAULT_FORCE_COLUMNS = (
    "corrected_Fx_N",
    "corrected_Fy_N",
    "corrected_Fz_N",
    "Tx_Nm",
    "Ty_Nm",
    "Tz_Nm",
)


def build_force_windows(
    force_t: np.ndarray,
    force_vals: np.ndarray,
    sample_ns: np.ndarray,
    window: int,
) -> np.ndarray:
    """Build a causal per-sample force history window.

    For each final sample timestamp ``sample_ns[k]`` (already anchored on the
    SAME timeline as every other modality, i.e. after motion filtering and
    downsampling), collect the most recent ``window`` raw force samples with
    ``force_t <= sample_ns[k]``. If fewer than ``window`` samples exist (episode
    start), front-pad by repeating the earliest available sample.

    Anchoring by absolute time (``t_perf_ns``) — not by "previous kept sample" —
    keeps the window correct even though the kept timeline is non-uniform.

    Args:
        force_t: (R,) sorted int64 perf-counter timestamps for the full robot log.
        force_vals: (R, force_dim) raw wrench values for the full robot log.
        sample_ns: (N,) int64 absolute timestamps of the final kept samples.
        window: number of samples W_f per output window.

    Returns:
        (N, window, force_dim) float32 array.
    """
    N = int(sample_ns.shape[0])
    force_dim = int(force_vals.shape[1])
    out = np.zeros((N, int(window), force_dim), dtype=np.float32)
    # hi[k] = number of force rows with force_t <= sample_ns[k] (exclusive upper bound).
    hi_all = np.searchsorted(force_t, sample_ns, side="right")
    for k in range(N):
        hi = int(hi_all[k])
        if hi <= 0:
            # No force sample at or before this timestamp; fall back to the first row.
            seg = force_vals[0:1]
        else:
            lo = max(0, hi - int(window))
            seg = force_vals[lo:hi]
        if seg.shape[0] >= int(window):
            seg = seg[-int(window):]
        elif seg.shape[0] > 0:
            pad = np.repeat(seg[0:1], int(window) - seg.shape[0], axis=0)
            seg = np.concatenate([pad, seg], axis=0)
        else:
            seg = np.repeat(force_vals[0:1], int(window), axis=0)
        out[k] = seg.astype(np.float32, copy=False)
    return out


def yaw_deg_to_quat_xyzw(yaw_deg: np.ndarray) -> np.ndarray:
    yaw_rad = np.deg2rad(yaw_deg.astype(np.float64))
    half = yaw_rad / 2.0
    quat = np.zeros((yaw_deg.shape[0], 4), dtype=np.float32)
    quat[:, 2] = np.sin(half).astype(np.float32)
    quat[:, 3] = np.cos(half).astype(np.float32)
    return quat


def wrap_degrees(angle_deg: np.ndarray) -> np.ndarray:
    return (angle_deg + 180.0) % 360.0 - 180.0


def center_crop_resize(frame_bgr: np.ndarray, image_size: int) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    side = min(h, w)
    y0 = (h - side) // 2
    x0 = (w - side) // 2
    cropped = frame_bgr[y0 : y0 + side, x0 : x0 + side]
    return cv2.resize(cropped, (image_size, image_size), interpolation=cv2.INTER_AREA)


def read_selected_video_frames(video_path: Path, frame_indices: np.ndarray, image_size: int) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"could not open video: {video_path}")
    frames: list[np.ndarray] = []
    try:
        current = -1
        for target in frame_indices.tolist():
            target_i = int(target)
            if target_i < 0:
                raise ValueError(f"negative frame index {target_i} for {video_path}")
            if target_i <= current:
                cap.set(cv2.CAP_PROP_POS_FRAMES, target_i)
                current = target_i - 1
            while current < target_i:
                ok, frame = cap.read()
                current += 1
                if not ok:
                    raise RuntimeError(f"failed to decode frame {target_i} from {video_path}")
            frames.append(center_crop_resize(frame, image_size))
    finally:
        cap.release()
    return frames


def motion_keep_indices(
    eef_pos: np.ndarray,
    yaw_deg: np.ndarray,
    distance_threshold_m: float | None,
    rotation_threshold_deg: float | None,
) -> np.ndarray:
    if eef_pos.shape[0] <= 2:
        return np.arange(eef_pos.shape[0], dtype=np.int64)

    use_distance = distance_threshold_m is not None and float(distance_threshold_m) > 0.0
    use_rotation = rotation_threshold_deg is not None and float(rotation_threshold_deg) > 0.0
    if not use_distance and not use_rotation:
        return np.arange(eef_pos.shape[0], dtype=np.int64)

    keep: list[int] = [0]
    ref_pos = eef_pos[0]
    ref_yaw = float(yaw_deg[0])
    for i in range(1, eef_pos.shape[0] - 1):
        moved_enough = (
            use_distance
            and float(np.linalg.norm(eef_pos[i] - ref_pos)) >= float(distance_threshold_m)
        )
        yaw_delta = abs(float(wrap_degrees(np.asarray([float(yaw_deg[i]) - ref_yaw]))[0]))
        rotated_enough = use_rotation and yaw_delta >= float(rotation_threshold_deg)
        if moved_enough or rotated_enough:
            keep.append(i)
            ref_pos = eef_pos[i]
            ref_yaw = float(yaw_deg[i])

    last_i = eef_pos.shape[0] - 1
    if keep[-1] != last_i:
        keep.append(last_i)
    return np.asarray(keep, dtype=np.int64)


def force_gated_motion_keep_indices(
    eef_pos: np.ndarray,
    yaw_deg: np.ndarray,
    force_mag: np.ndarray,
    distance_threshold_m: float | None,
    rotation_threshold_deg: float | None,
    force_gate_n: float,
) -> np.ndarray:
    """Force-gated distance/rotation resampling.

    Samples with |F| >= force_gate_n (firm contact / real drawing) are ALWAYS kept
    at their original cadence (preserves timing -> force unchanged). Samples with
    |F| < force_gate_n (approach / lift / light touch) are distance/rotation
    resampled, dropping near-stationary frames. The distance/rotation reference is
    reset on every kept sample (firm or resampled).
    """
    n = eef_pos.shape[0]
    if n <= 2:
        return np.arange(n, dtype=np.int64)
    use_distance = distance_threshold_m is not None and float(distance_threshold_m) > 0.0
    use_rotation = rotation_threshold_deg is not None and float(rotation_threshold_deg) > 0.0

    keep = [0]
    ref_pos = eef_pos[0]
    ref_yaw = float(yaw_deg[0])
    for i in range(1, n - 1):
        if float(force_mag[i]) >= float(force_gate_n):
            keep.append(i); ref_pos = eef_pos[i]; ref_yaw = float(yaw_deg[i])
            continue
        moved = use_distance and float(np.linalg.norm(eef_pos[i] - ref_pos)) >= float(distance_threshold_m)
        yaw_delta = abs(float(wrap_degrees(np.asarray([float(yaw_deg[i]) - ref_yaw]))[0]))
        rotated = use_rotation and yaw_delta >= float(rotation_threshold_deg)
        if moved or rotated:
            keep.append(i); ref_pos = eef_pos[i]; ref_yaw = float(yaw_deg[i])

    last_i = n - 1
    if keep[-1] != last_i:
        keep.append(last_i)
    return np.asarray(keep, dtype=np.int64)


def progress_iter(iterable, *, total: int | None = None, desc: str = ""):
    if tqdm is None:
        return iterable
    return tqdm(iterable, total=total, desc=desc, unit="episode")


def reconstruct_gripper_state(open_v: np.ndarray, close_v: np.ndarray) -> tuple[np.ndarray, int]:
    """Integrate momentary gripper button events into a piecewise-constant state.

    ``open_v``/``close_v`` are 0/1 momentary button streams from the haptic
    device (``win_grip_open``/``win_grip_close`` columns). A rising edge of
    ``close`` sets the state to 1 (holding); a rising edge of ``open`` sets it
    to 0 (released). The initial state is inferred from the FIRST event in the
    episode: first event ``open`` -> started holding (1); first event
    ``close`` -> started released (0); no events -> holding (1) throughout
    (object pre-grasped before recording, the common case).

    Returns (state array float32 in {0,1}, number of edges).
    """
    open_edge = (open_v[1:] >= 0.5) & (open_v[:-1] < 0.5)
    close_edge = (close_v[1:] >= 0.5) & (close_v[:-1] < 0.5)
    first_open = int(np.argmax(open_edge)) + 1 if open_edge.any() else None
    first_close = int(np.argmax(close_edge)) + 1 if close_edge.any() else None
    if first_open is None and first_close is None:
        init = 1.0
    elif first_close is None or (first_open is not None and first_open < first_close):
        init = 1.0
    else:
        init = 0.0
    g = np.full(open_v.shape[0], init, dtype=np.float32)
    state = init
    n_edges = 0
    for i in range(1, open_v.shape[0]):
        if close_edge[i - 1]:
            state = 1.0; n_edges += 1
        elif open_edge[i - 1]:
            state = 0.0; n_edges += 1
        g[i] = state
    return g, n_edges


def make_episode_arrays(
    episode_dir: Path,
    *,
    hz: float,
    include_idle: bool,
    distance_threshold_m: float | None,
    rotation_threshold_deg: float | None,
    downsample_stride: int,
    time_base: str,
    master_camera: str,
    state_match: str,
    video_match: str,
    action_mode: str,
    force_window: int = 0,
    force_columns: tuple[str, ...] = DEFAULT_FORCE_COLUMNS,
    force_gate_threshold: float = 0.0,
    force_constant_yaw: float | None = None,
    rotation_encoding: str = "quat",
    state_command_mode: str = "previous",
    initial_yaw_deg: float | None = None,
) -> EpisodeArrays:
    if state_command_mode not in ("previous", "legacy"):
        raise ValueError(f"unsupported state_command_mode={state_command_mode!r}")
    robot_rows = read_csv_rows(episode_dir / "robot_control.csv")
    if not robot_rows:
        raise ValueError(f"{episode_dir}: robot_control.csv is empty")

    robot_t = load_int_column(robot_rows, "t_perf_ns")
    extract_force = int(force_window) > 0
    if extract_force:
        # Full-resolution wrench timeline (all rows, ~125Hz): force_t == robot_t.
        force_vals_full = np.stack(
            [load_float_column(robot_rows, col) for col in force_columns], axis=1
        ).astype(np.float32)
    cmd_sent = load_int_column(robot_rows, "cmd_sent")
    if include_idle or not np.any(cmd_sent == 1):
        valid_robot_t = robot_t
    else:
        valid_robot_t = robot_t[cmd_sent == 1]

    frame_times: dict[str, np.ndarray] = {}
    frame_numbers: dict[str, np.ndarray] = {}
    for cam in CAMERAS:
        rows = read_csv_rows(episode_dir / f"{cam}_frames.csv")
        if not rows:
            raise ValueError(f"{episode_dir}: {cam}_frames.csv is empty")
        frame_times[cam] = load_int_column(rows, "t_capture_perf_ns")
        frame_numbers[cam] = load_int_column(rows, "frame_index")

    start_ns = int(max(valid_robot_t[0], *(frame_times[cam][0] for cam in CAMERAS)))
    stop_ns = int(min(valid_robot_t[-1], *(frame_times[cam][-1] for cam in CAMERAS)))
    if time_base == "grid":
        dt_ns = int(round(1_000_000_000 / float(hz)))
        sample_ns = np.arange(start_ns, stop_ns + 1, dt_ns, dtype=np.int64)
    elif time_base == "video":
        master_times = frame_times[str(master_camera)]
        keep = (master_times >= start_ns) & (master_times <= stop_ns)
        sample_ns = master_times[keep].astype(np.int64)
    else:
        raise ValueError(f"unsupported time_base={time_base!r}")

    if sample_ns.shape[0] < 2:
        raise ValueError(f"{episode_dir}: not enough aligned samples after trimming")
    timestamps = (sample_ns - sample_ns[0]).astype(np.float64) / 1e9

    ridx = match_indices(robot_t, sample_ns, state_match)
    curr_x = load_float_column(robot_rows, "curr_x_m")[ridx]
    curr_y = load_float_column(robot_rows, "curr_y_m")[ridx]
    curr_z = load_float_column(robot_rows, "curr_z_m")[ridx]
    target_x = load_float_column(robot_rows, "target_x_m")[ridx]
    target_y = load_float_column(robot_rows, "target_y_m")[ridx]
    target_z = load_float_column(robot_rows, "target_z_m")[ridx]
    raw_target_yaw = load_float_column(robot_rows, "target_yaw_deg")
    target_yaw = raw_target_yaw[ridx]
    initial_command_yaw = float(target_yaw[0])  # legacy compatibility only
    if state_command_mode == "previous":
        if force_constant_yaw is not None:
            initial_command_yaw = float(force_constant_yaw)
        else:
            earlier_sent = np.flatnonzero((robot_t < sample_ns[0]) & (cmd_sent == 1))
            if earlier_sent.size:
                initial_command_yaw = float(raw_target_yaw[earlier_sent[-1]])
            elif initial_yaw_deg is not None:
                initial_command_yaw = float(initial_yaw_deg)
            else:
                # Never use the first action target to initialize its own input.
                anchors = [episode_dir / "anchor.json", episode_dir.parent / "anchor.json"]
                anchor_path = next((path for path in anchors if path.is_file()), None)
                if anchor_path is None:
                    raise ValueError(f"{episode_dir}: no pre-start yaw command or anchor; pass --initial-yaw-deg")
                initial_command_yaw = float(json.loads(anchor_path.read_text())["yaw_deg"])
        if not math.isfinite(initial_command_yaw):
            raise ValueError("initial yaw must be finite")
    if force_constant_yaw is not None:
        # Data collected with a physically locked gripper (e.g. --orient-aim)
        # still logs the un-executed pen yaw in target_yaw_deg, so the column
        # swings while the gripper never rotated. Replace it with the constant
        # the gripper was actually held at (and will be locked to at deploy) so
        # the action/state rotation matches the imagery.
        target_yaw = np.full_like(target_yaw, float(force_constant_yaw))
    if state_command_mode == "legacy":
        initial_command_yaw = float(target_yaw[0])

    eef_pos = np.stack([curr_x, curr_y, curr_z], axis=1).astype(np.float32)
    gripper_qpos = np.zeros((sample_ns.shape[0], 2), dtype=np.float32)
    # Gripper auto-detection: newer recordings log the haptic device's momentary
    # open/close buttons. When the columns exist, integrate them into a 0/1
    # holding state, expose the target as a trailing action dimension, and in
    # previous mode expose the prior final-sample command in gripper_qpos[:, 0].
    # Older recordings (no columns) retain two zero gripper state channels.
    has_gripper = "win_grip_open" in robot_rows[0] and "win_grip_close" in robot_rows[0]
    if has_gripper:
        grip_full, _ = reconstruct_gripper_state(
            load_float_column(robot_rows, "win_grip_open"),
            load_float_column(robot_rows, "win_grip_close"),
        )
        grip_grid = grip_full[ridx]
        gripper_qpos[:, 0] = grip_grid
        # Before this observation, not the action being labelled at it. The
        # raw log only records button commands, not measured jaw position.
        before_start = int(np.searchsorted(robot_t, sample_ns[0], side="left")) - 1
        initial_grip = float(grip_full[max(0, before_start)])
    else:
        grip_grid = None
    joint_pos = np.zeros((sample_ns.shape[0], 7), dtype=np.float32)

    frame_indices: dict[str, np.ndarray] = {}
    for cam in CAMERAS:
        if time_base == "video" and cam == str(master_camera):
            fidx = match_indices(frame_times[cam], sample_ns, "nearest")
        else:
            fidx = match_indices(frame_times[cam], sample_ns, video_match)
        frame_indices[cam] = frame_numbers[cam][fidx].astype(np.int64)

    if float(force_gate_threshold) > 0.0:
        # Force-gated: resample only low-force (|F| < gate) samples; keep firm contact.
        fmag_grid = np.sqrt(
            load_float_column(robot_rows, "corrected_Fx_N")[ridx] ** 2
            + load_float_column(robot_rows, "corrected_Fy_N")[ridx] ** 2
            + load_float_column(robot_rows, "corrected_Fz_N")[ridx] ** 2
        )
        keep_idx = force_gated_motion_keep_indices(
            eef_pos,
            target_yaw,
            fmag_grid,
            distance_threshold_m,
            rotation_threshold_deg,
            float(force_gate_threshold),
        )
    else:
        keep_idx = motion_keep_indices(
            eef_pos,
            target_yaw,
            distance_threshold_m,
            rotation_threshold_deg,
        )
    if keep_idx.shape[0] != eef_pos.shape[0]:
        timestamps = timestamps[keep_idx]
        sample_ns = sample_ns[keep_idx]
        eef_pos = eef_pos[keep_idx]
        gripper_qpos = gripper_qpos[keep_idx]
        joint_pos = joint_pos[keep_idx]
        frame_indices = {
            cam: indices[keep_idx]
            for cam, indices in frame_indices.items()
        }
        target_x = target_x[keep_idx]
        target_y = target_y[keep_idx]
        target_z = target_z[keep_idx]
        curr_x = curr_x[keep_idx]
        curr_y = curr_y[keep_idx]
        curr_z = curr_z[keep_idx]
        target_yaw = target_yaw[keep_idx]
        if grip_grid is not None:
            grip_grid = grip_grid[keep_idx]

    def encode_rotation(yaw_deg: np.ndarray) -> np.ndarray:
        # 'quat': z-axis quaternion (N,4). 'yaw': raw degrees as a scalar column
        # (N,1) - valid because this rig only rotates about z and operates far
        # from the +-180deg wrap; normalization absorbs the unit/scale.
        if rotation_encoding == "yaw":
            return yaw_deg.astype(np.float32)[:, None]
        return yaw_deg_to_quat_xyzw(yaw_deg)

    # Determine predecessor commands AFTER all filtering and stride selection.
    # Otherwise stride=3 would pair action[t] with yaw[t-1] on the discarded
    # fine grid instead of the previous command actually represented at deploy.
    if int(downsample_stride) > 1:
        keep_idx = np.arange(0, timestamps.shape[0], int(downsample_stride), dtype=np.int64)
        timestamps = timestamps[keep_idx]
        sample_ns = sample_ns[keep_idx]
        eef_pos = eef_pos[keep_idx]
        gripper_qpos = gripper_qpos[keep_idx]
        joint_pos = joint_pos[keep_idx]
        frame_indices = {cam: indices[keep_idx] for cam, indices in frame_indices.items()}
        target_x, target_y, target_z = target_x[keep_idx], target_y[keep_idx], target_z[keep_idx]
        curr_x, curr_y, curr_z = curr_x[keep_idx], curr_y[keep_idx], curr_z[keep_idx]
        target_yaw = target_yaw[keep_idx]
        if grip_grid is not None:
            grip_grid = grip_grid[keep_idx]

    previous_target_yaw = np.concatenate([[initial_command_yaw], target_yaw[:-1]])
    if action_mode == "absolute":
        eef_quat = encode_rotation(target_yaw).astype(np.float32)
        action_pos = np.stack([target_x, target_y, target_z], axis=1)
        action_quat = encode_rotation(target_yaw)
    elif action_mode == "delta":
        delta_yaw = wrap_degrees(target_yaw - previous_target_yaw)
        eef_quat = encode_rotation(previous_target_yaw).astype(np.float32)
        action_pos = np.stack([target_x - curr_x, target_y - curr_y, target_z - curr_z], axis=1)
        action_quat = encode_rotation(delta_yaw)
    else:
        raise ValueError(f"unsupported action_mode={action_mode!r}")
    if state_command_mode == "previous":
        eef_quat = encode_rotation(previous_target_yaw).astype(np.float32)
        if has_gripper:
            gripper_qpos[:, 0] = np.concatenate([[initial_grip], grip_grid[:-1]])
    actions = np.concatenate([action_pos, action_quat], axis=1).astype(np.float32)
    if has_gripper:
        # Target holding state (absolute in both action modes).
        actions = np.concatenate([actions, grip_grid[:, None].astype(np.float32)], axis=1)

    if timestamps.shape[0] < 2:
        raise ValueError(f"{episode_dir}: not enough samples after filtering/downsampling")

    # Force windows are built LAST, anchored on the final kept sample timeline
    # (after motion filtering + downsampling), so force[k] aligns exactly with
    # actions[k]/images[k]/state[k]. Anchored by absolute t_perf_ns, robust to the
    # non-uniform kept timeline.
    force_window_arr: np.ndarray | None = None
    if extract_force:
        force_window_arr = build_force_windows(
            force_t=robot_t,
            force_vals=force_vals_full,
            sample_ns=sample_ns,
            window=int(force_window),
        )

    return EpisodeArrays(
        episode_id=episode_dir.name,
        timestamps=timestamps,
        actions=actions,
        eef_pos=eef_pos,
        eef_quat=eef_quat,
        gripper_qpos=gripper_qpos,
        joint_pos=joint_pos,
        frame_indices=frame_indices,
        source_episode_dir=episode_dir,
        trim_start_perf_ns=start_ns,
        trim_stop_perf_ns=stop_ns,
        force_window=force_window_arr,
        has_gripper=has_gripper,
    )


def write_dataset(group: h5py.Group, name: str, data: np.ndarray, compression: str | None = "gzip") -> None:
    if name in group:
        del group[name]
    kwargs: dict[str, Any] = {}
    if compression is not None:
        kwargs["compression"] = compression
        kwargs["compression_opts"] = 4
    group.create_dataset(name, data=data, **kwargs)


def discover_complete_episodes(batch_dir: Path) -> list[Path]:
    metadata_path = batch_dir / "batch_metadata.json"
    if not metadata_path.exists():
        return [p for p in sorted(batch_dir.glob("episode_*")) if p.is_dir()]

    with metadata_path.open("r", encoding="utf-8") as f:
        metadata = json.load(f)

    episodes: list[Path] = []
    skipped: list[str] = []
    for item in metadata.get("episodes", []):
        episode_id = str(item.get("episode_id", ""))
        status = str(item.get("status", ""))
        episode_dir = Path(str(item.get("episode_dir", batch_dir / episode_id)))
        if not episode_dir.is_absolute():
            episode_dir = batch_dir / episode_dir
        if not episode_dir.is_dir() and episode_id:
            episode_dir = batch_dir / episode_id
        if status == "complete" and episode_dir.is_dir():
            episodes.append(episode_dir)
        else:
            skipped.append(f"{episode_id or episode_dir.name}:{status or 'unknown'}")

    if skipped:
        print(f"Skipping non-complete episodes: {', '.join(skipped)}")
    return episodes


def write_run_config(
    path: Path,
    *,
    output_root: Path,
    image_size: int,
    task_slug: str,
    force_window: int = 0,
    force_dim: int = 6,
    rotation_encoding: str = "quat",
    has_gripper: bool = False,
) -> None:
    use_force = int(force_window) > 0
    rot_dim = 1 if rotation_encoding == "yaw" else 4
    rot_state_path = "obs/robot0_eef_yaw" if rotation_encoding == "yaw" else "obs/robot0_eef_quat"
    features = [
        {
            "key": "actions",
            "shape": [3 + rot_dim + (1 if has_gripper else 0)],
            "source_type": "hdf5",
            "paths": ["actions"],
            "camera_names": [],
            "history": 0,
            "future": 15,
        },
        {
            "key": "state",
            "shape": [5 + rot_dim],
            "source_type": "hdf5",
            "paths": [
                "obs/robot0_eef_pos",
                rot_state_path,
                "obs/robot0_gripper_qpos",
            ],
            "camera_names": [],
            "history": 0,
            "future": 0,
        },
        {
            "key": "images",
            "shape": [3, int(image_size), int(image_size)],
            "source_type": "video",
            "paths": [],
            "camera_names": list(CAMERAS),
            "history": 0,
            "future": 0,
        },
    ]
    if use_force:
        features.append(
            {
                "key": "force",
                "shape": [int(force_window), int(force_dim)],
                "source_type": "hdf5",
                "paths": ["obs/force_window"],
                "camera_names": [],
                "history": 0,
                "future": 0,
            }
        )
    config = {
        "version": 1,
        "seed": 0,
        "feature": {"features": features, "history_padding": "first"},
        "dataset": {
            "data_dir": str(output_root),
            "cameras": list(CAMERAS),
            "split": {"val_fraction": 0.0, "split_seed": 0},
            "task_filter": {
                "include_task_slugs": [task_slug],
                "exclude_task_slugs": [],
            },
            "sampling": {
                "k_passes": 1,
                "active_window_shards": 1,
                "locality_block_size": 32,
                "predecode_next_block": True,
                "frame_cache_max_entries": 2048,
                "profile_timing": False,
                "profile_every_samples": 500,
                "log_stall_ms": 200.0,
            },
            "loader": {"batch_size": 16, "num_workers": 2, "prefetch_factor": 2},
        },
        "processor": {
            "normalization_type": "minmax",
            "normalize_actions": True,
            "normalize_states": True,
            "add_task_indices": True,
            "obj_to_idx": {"fanuc": 0},
            "container_to_idx": {"haptic": 0},
            "norm_type_overrides": ({"force": "zscore"} if use_force else {}),
        },
        "model": {
            "vision_model_size": "small",
            "raw_image_size": int(image_size),
            "crop": False,
            "crop_size": int(image_size),
            "crop_is_random": False,
            "freeze_vision_backbone": True,
            "pooled_dim": 64,
            "fusion_num_layers": 4,
            "fusion_num_heads": 8,
            "fusion_ff_dim": 256,
            "fusion_dropout": 0.1,
            "fusion_mask_type": "none",
            "camera_feature_combine": "concat",
            "num_query_tokens": 2,
            "down_dims": [128, 256, 512],
            "use_force": bool(use_force),
            "force_dim": int(force_dim),
            "force_window": int(force_window) if use_force else 64,
            "force_encoder_hidden": 64,
            "force_encoder_layers": 2,
            "force_encoder_kernel_size": 5,
            "force_num_tokens": 1,
            "force_dropout": 0.0,
        },
        "algo": {
            "path_type": "linear",
            "scheduler_type": "uniform",
            "solver_type": "euler",
            "num_inference_steps": 10,
            "guidance_scale": 1.0,
            "velocity_clamp": None,
            "sigma_min": 0.0001,
            "sigma_schedule": "constant",
            "ot_reg": 0.05,
            "time_eps": 0.0,
            "t_max": 0.999,
        },
        "train": {
            "device": "cuda:0",
            "lr": 0.0001,
            "weight_decay": 0.0001,
            "amp": True,
            "grad_clip_norm": 1.0,
            "num_steps": 10000,
            "num_data_warmup": 10,
            "log_every": 100,
            "eval_every": 500,
            "eval_num_batches": 5,
            "eval_best_of_k": 1,
            "save_every": 1000,
            "lr_schedule": {"type": "cosine", "warmup_steps": 500, "min_lr_ratio": 0.0001},
        },
        "logging": {
            "out_dir": f"runs/{task_slug}",
            "wandb": {"enabled": False, "project": "robot_flow_training", "run_name": task_slug},
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)


def convert_batch(args: argparse.Namespace) -> dict[str, Any]:
    if args.distance_threshold_m is not None and float(args.distance_threshold_m) < 0:
        raise ValueError("--distance-threshold-m must be non-negative")
    if args.distance_threshold_m == 0:
        args.distance_threshold_m = None
    if args.rotation_threshold_deg is not None and float(args.rotation_threshold_deg) < 0:
        raise ValueError("--rotation-threshold-deg must be non-negative")
    if args.rotation_threshold_deg == 0:
        args.rotation_threshold_deg = None
    if int(args.downsample_stride) <= 0:
        raise ValueError("--downsample-stride must be positive")
    if args.max_episodes is not None and int(args.max_episodes) <= 0:
        raise ValueError("--max-episodes must be positive")

    force_columns = tuple(c.strip() for c in str(args.force_columns).split(",") if c.strip())
    force_window = 0 if bool(args.no_force) else int(args.force_window)
    if force_window < 0:
        raise ValueError("--force-window must be >= 0")
    if force_window > 0 and not force_columns:
        raise ValueError("--force-columns must be non-empty when force extraction is enabled")
    force_dim = len(force_columns)

    batch_dirs = [path.resolve() for path in args.batch_dir]
    for batch_dir in batch_dirs:
        if not batch_dir.exists():
            raise FileNotFoundError(batch_dir)
    output_root = args.output_root.resolve()
    task_dir = output_root / args.task_slug
    if output_root.exists() and args.overwrite:
        shutil.rmtree(output_root)
    if output_root.exists() and not args.overwrite:
        raise FileExistsError(f"{output_root} exists; pass --overwrite or choose another --output-root")

    shards_dir = task_dir / "shards"
    videos_dir = task_dir / "videos_shards"
    for cam in CAMERAS:
        (videos_dir / cam).mkdir(parents=True, exist_ok=True)
    shards_dir.mkdir(parents=True, exist_ok=True)

    episodes: list[Path] = []
    for batch_dir in batch_dirs:
        episodes.extend(discover_complete_episodes(batch_dir))
    if not episodes:
        raise ValueError(f"no complete episode directories found in {batch_dirs}")
    total_discovered_episodes = len(episodes)
    if args.max_episodes is not None:
        max_episodes = int(args.max_episodes)
        if args.episode_selection == "random":
            rng = random.Random(int(args.episode_seed))
            episodes = rng.sample(episodes, k=min(max_episodes, len(episodes)))
            episodes = sorted(episodes, key=lambda path: path.name)
        else:
            episodes = episodes[:max_episodes]

    converted: list[EpisodeArrays] = []
    skipped_complete: list[dict[str, str]] = []
    for ep in progress_iter(episodes, total=len(episodes), desc="Align episodes"):
        try:
            converted.append(
                make_episode_arrays(
                    ep,
                    hz=args.hz,
                    include_idle=args.include_idle,
                    distance_threshold_m=args.distance_threshold_m,
                    rotation_threshold_deg=args.rotation_threshold_deg,
                    downsample_stride=int(args.downsample_stride),
                    time_base=str(args.time_base),
                    master_camera=str(args.master_camera),
                    state_match=str(args.state_match),
                    video_match=str(args.video_match),
                    action_mode=str(args.action_mode),
                    force_window=force_window,
                    force_columns=force_columns,
                    force_gate_threshold=float(args.force_gate_threshold),
                    force_constant_yaw=args.force_constant_yaw,
                    rotation_encoding=str(args.rotation_encoding),
                    state_command_mode=str(args.state_command_mode),
                    initial_yaw_deg=args.initial_yaw_deg,
                )
            )
        except Exception as error:
            skipped_complete.append({"episode_dir": str(ep), "reason": str(error)})
            print(f"Skipping invalid complete episode {ep}: {error}")
    if not converted:
        raise ValueError("no complete episodes could be converted")
    gripper_flags = {ep.has_gripper for ep in converted}
    if len(gripper_flags) > 1:
        with_g = [ep.episode_id for ep in converted if ep.has_gripper]
        without_g = [ep.episode_id for ep in converted if not ep.has_gripper]
        raise ValueError(
            "mixed gripper recording formats in one dataset: "
            f"{len(with_g)} episodes have win_grip_open/close columns "
            f"(e.g. {with_g[:3]}), {len(without_g)} do not (e.g. {without_g[:3]}). "
            "Convert them as separate datasets."
        )
    dataset_has_gripper = converted[0].has_gripper
    if dataset_has_gripper:
        print(f"Gripper columns detected: appending holding-state action dim (action_dim={converted[0].actions.shape[1]})")
    shard_name = "shard_000.hdf5"
    shard_hdf5_rel = f"shards/{shard_name}"
    shard_hdf5_path = shards_dir / shard_name
    video_paths = {
        cam: videos_dir / cam / "shard_000.mp4"
        for cam in CAMERAS
    }
    writers: dict[str, cv2.VideoWriter] = {}
    sidecars: dict[str, dict[str, Any]] = {}
    frame_cursor = {cam: 0 for cam in CAMERAS}
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    for cam in CAMERAS:
        writer = cv2.VideoWriter(
            str(video_paths[cam]),
            fourcc,
            float(args.hz),
            (int(args.image_size), int(args.image_size)),
        )
        if not writer.isOpened():
            raise RuntimeError(f"could not open video writer: {video_paths[cam]}")
        writers[cam] = writer
        sidecars[cam] = {
            "video_backend": "opencv",
            "codec": "mp4v",
            "fps": float(args.hz),
            "height": int(args.image_size),
            "width": int(args.image_size),
            "frames": 0,
            "cam": cam,
            "shard": "shard_000",
            "time_axis": {"type": "hdf5", "dataset_path": "/data/<demo_key>/modalities/images/<cam>/timestamps"},
            "segments": [],
        }

    shard_demos: list[dict[str, Any]] = []
    try:
        with h5py.File(shard_hdf5_path, "w") as h5:
            h5.attrs["source_batch_dir"] = json.dumps([str(path) for path in batch_dirs])
            h5.attrs["task_instruction"] = str(args.task)
            h5.attrs["timestamps_hz"] = float(args.hz)
            h5.attrs["video_fps"] = float(args.hz)
            h5.attrs["format_version"] = 2
            h5.attrs["action_mode"] = str(args.action_mode)
            h5.attrs["rotation_encoding"] = str(args.rotation_encoding)
            h5.attrs["has_gripper"] = bool(dataset_has_gripper)
            h5.attrs["state_command_mode"] = str(args.state_command_mode)
            h5.attrs["state_gripper_mode"] = "previous_kept_command" if args.state_command_mode == "previous" else "same_step_target"
            h5.attrs["initial_yaw_source"] = "pre_start_sent_command_then_override_or_anchor"
            h5.attrs["action_rotation_mode"] = action_rotation_mode(str(args.action_mode), str(args.rotation_encoding))
            h5.attrs["state_rotation_mode"] = state_rotation_mode(str(args.action_mode), str(args.rotation_encoding), str(args.state_command_mode))
            h5.attrs["distance_threshold_m"] = -1.0 if args.distance_threshold_m is None else float(args.distance_threshold_m)
            h5.attrs["rotation_threshold_deg"] = -1.0 if args.rotation_threshold_deg is None else float(args.rotation_threshold_deg)
            if args.force_constant_yaw is not None:
                h5.attrs["force_constant_yaw_deg"] = float(args.force_constant_yaw)
            h5.attrs["time_base"] = str(args.time_base)
            h5.attrs["master_camera"] = str(args.master_camera)
            h5.attrs["state_match"] = str(args.state_match)
            h5.attrs["video_match"] = str(args.video_match)
            h5.attrs["downsample_stride"] = int(args.downsample_stride)
            root = h5.require_group("data")

            for demo_index, ep in progress_iter(
                enumerate(converted),
                total=len(converted),
                desc="Write dataset",
            ):
                demo_key = f"demo_{demo_index:06d}"
                g = root.require_group(demo_key)
                g.attrs["instruction"] = str(args.task)
                g.attrs["length"] = int(ep.actions.shape[0])
                g.attrs["source_episode_id"] = ep.episode_id
                g.attrs["source_episode_dir"] = str(ep.source_episode_dir)
                g.attrs["trim_start_perf_ns"] = int(ep.trim_start_perf_ns)
                g.attrs["trim_stop_perf_ns"] = int(ep.trim_stop_perf_ns)

                write_dataset(g, "actions", ep.actions)
                write_dataset(g, "timestamps", ep.timestamps, compression=None)
                obs = g.require_group("obs")
                write_dataset(obs, "robot0_eef_pos", ep.eef_pos)
                rot_state_name = "robot0_eef_yaw" if str(args.rotation_encoding) == "yaw" else "robot0_eef_quat"
                write_dataset(obs, rot_state_name, ep.eef_quat)
                write_dataset(obs, "robot0_gripper_qpos", ep.gripper_qpos)
                write_dataset(obs, "robot0_joint_pos", ep.joint_pos)
                if ep.force_window is not None:
                    write_dataset(obs, "force_window", ep.force_window)

                mods = g.require_group("modalities")
                m_act = mods.require_group("actions")
                write_dataset(m_act, "timestamps", ep.timestamps, compression=None)
                m_act.attrs["timestamps_source"] = "fanuc_aligned_perf_counter"
                m_act["data"] = g["actions"]

                m_robot = mods.require_group("robot_state")
                write_dataset(m_robot, "timestamps", ep.timestamps, compression=None)
                m_robot.attrs["timestamps_source"] = "fanuc_aligned_perf_counter"
                for name in ("robot0_eef_pos", rot_state_name, "robot0_gripper_qpos", "robot0_joint_pos"):
                    m_robot[name] = obs[name]

                m_img_root = mods.require_group("images")
                for cam in CAMERAS:
                    frames = read_selected_video_frames(
                        ep.source_episode_dir / f"{cam}.mp4",
                        ep.frame_indices[cam],
                        int(args.image_size),
                    )
                    frame_start = frame_cursor[cam]
                    for frame in frames:
                        writers[cam].write(frame)
                    frame_cursor[cam] += len(frames)
                    sidecars[cam]["segments"].append(
                        {
                            "demo_key": demo_key,
                            "frame_start": int(frame_start),
                            "frame_count": int(len(frames)),
                            "timestamps_source": "fanuc_aligned_perf_counter",
                            "timestamps_dataset": f"/data/{demo_key}/modalities/images/{cam}/timestamps",
                            "source_episode_id": ep.episode_id,
                        }
                    )
                    m_cam = m_img_root.require_group(cam)
                    write_dataset(m_cam, "timestamps", ep.timestamps, compression=None)
                    m_cam.attrs["timestamps_source"] = "fanuc_aligned_perf_counter"

                shard_demos.append(
                    {
                        "demo_key": demo_key,
                        "task": str(args.task),
                        "task_slug": str(args.task_slug),
                        "length": int(ep.actions.shape[0]),
                        "source_episode_id": ep.episode_id,
                        "timestamps_source": "fanuc_aligned_perf_counter",
                        "modalities": {
                            "actions": {
                                "length": int(ep.actions.shape[0]),
                                "timestamps_dataset": f"/data/{demo_key}/modalities/actions/timestamps",
                                "data_dataset": f"/data/{demo_key}/actions",
                            },
                            "robot_state": {
                                "length": int(ep.actions.shape[0]),
                                "timestamps_dataset": f"/data/{demo_key}/modalities/robot_state/timestamps",
                                "data_group": f"/data/{demo_key}/obs",
                            },
                            "images": {
                                cam: {
                                    "frame_count": int(ep.actions.shape[0]),
                                    "timestamps_dataset": f"/data/{demo_key}/modalities/images/{cam}/timestamps",
                                }
                                for cam in CAMERAS
                            },
                        },
                    }
                )
    finally:
        for writer in writers.values():
            writer.release()

    for cam in CAMERAS:
        sidecars[cam]["frames"] = int(frame_cursor[cam])
        with video_paths[cam].with_suffix(".json").open("w", encoding="utf-8") as f:
            json.dump(sidecars[cam], f, indent=2)

    task_manifest = {
        "version": 4,
        "task": str(args.task),
        "task_slug": str(args.task_slug),
        "source_batch_dir": [str(path) for path in batch_dirs],
        "timestamps_hz": float(args.hz),
        "video_fps": float(args.hz),
        "action_mode": str(args.action_mode),
        "rotation_encoding": str(args.rotation_encoding),
        "has_gripper": bool(dataset_has_gripper),
        "state_command_mode": str(args.state_command_mode),
        "state_gripper_mode": "previous_kept_command" if args.state_command_mode == "previous" else "same_step_target",
        "initial_yaw_deg": args.initial_yaw_deg,
        "initial_yaw_source": "pre_start_sent_command_then_override_or_anchor",
        "action_rotation_mode": action_rotation_mode(str(args.action_mode), str(args.rotation_encoding)),
        "state_rotation_mode": state_rotation_mode(str(args.action_mode), str(args.rotation_encoding), str(args.state_command_mode)),
        "distance_threshold_m": (
            None
            if args.distance_threshold_m is None
            else float(args.distance_threshold_m)
        ),
        "rotation_threshold_deg": (
            None
            if args.rotation_threshold_deg is None
            else float(args.rotation_threshold_deg)
        ),
        "time_base": str(args.time_base),
        "master_camera": str(args.master_camera),
        "state_match": str(args.state_match),
        "video_match": str(args.video_match),
        "downsample_stride": int(args.downsample_stride),
        "video_pack": "per_shard",
        "cameras": list(CAMERAS),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "created_by": {"script": Path(__file__).name},
        "schema": {
            "modalities": {
                "actions": {"storage": "hdf5", "data_dataset": "/data/<demo_key>/actions"},
                "robot_state": {
                    "storage": "hdf5",
                    "datasets": {
                        "robot0_eef_pos": "/data/<demo_key>/obs/robot0_eef_pos",
                        "robot0_eef_quat": "/data/<demo_key>/obs/robot0_eef_quat",
                        "robot0_gripper_qpos": "/data/<demo_key>/obs/robot0_gripper_qpos",
                        "robot0_joint_pos": "/data/<demo_key>/obs/robot0_joint_pos",
                    },
                },
                "images": {
                    "storage": "mp4_shard",
                    "pack": "per_shard",
                    "timestamps_dataset": "/data/<demo_key>/modalities/images/<cam>/timestamps",
                },
            }
        },
        "shards": [
            {
                "shard_id": 0,
                "hdf5": shard_hdf5_rel,
                "demos": shard_demos,
                "demo_keys": [d["demo_key"] for d in shard_demos],
                "videos": {
                    cam: {
                        "mp4": f"videos_shards/{cam}/shard_000.mp4",
                        "sidecar": f"videos_shards/{cam}/shard_000.json",
                    }
                    for cam in CAMERAS
                },
            }
        ],
    }
    with (task_dir / "demo_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(task_manifest, f, indent=2)

    dataset_manifest = {
        "version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_batch_dir": [str(path) for path in batch_dirs],
        "tasks": [
            {
                "task": str(args.task),
                "task_slug": str(args.task_slug),
                "manifest": f"{args.task_slug}/demo_manifest.json",
            }
        ],
    }
    with (output_root / "dataset_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(dataset_manifest, f, indent=2)

    report = {
        "batch_dir": [str(path) for path in batch_dirs],
        "output_root": str(output_root),
        "task_slug": str(args.task_slug),
        "hz": float(args.hz),
        "image_size": int(args.image_size),
        "include_idle": bool(args.include_idle),
        "action_mode": str(args.action_mode),
        "rotation_encoding": str(args.rotation_encoding),
        "has_gripper": bool(dataset_has_gripper),
        "state_command_mode": str(args.state_command_mode),
        "state_gripper_mode": "previous_kept_command" if args.state_command_mode == "previous" else "same_step_target",
        "initial_yaw_deg": args.initial_yaw_deg,
        "initial_yaw_source": "pre_start_sent_command_then_override_or_anchor",
        "action_rotation_mode": action_rotation_mode(str(args.action_mode), str(args.rotation_encoding)),
        "state_rotation_mode": state_rotation_mode(str(args.action_mode), str(args.rotation_encoding), str(args.state_command_mode)),
        "time_base": str(args.time_base),
        "master_camera": str(args.master_camera),
        "state_match": str(args.state_match),
        "video_match": str(args.video_match),
        "downsample_stride": int(args.downsample_stride),
        "distance_threshold_m": (
            None
            if args.distance_threshold_m is None
            else float(args.distance_threshold_m)
        ),
        "rotation_threshold_deg": (
            None
            if args.rotation_threshold_deg is None
            else float(args.rotation_threshold_deg)
        ),
        "max_episodes": None if args.max_episodes is None else int(args.max_episodes),
        "episode_selection": str(args.episode_selection),
        "episode_seed": int(args.episode_seed),
        "total_discovered_complete_episodes": int(total_discovered_episodes),
        "selected_complete_episodes": int(len(episodes)),
        "episodes": [
            {
                "source_episode_id": ep.episode_id,
                "demo_key": f"demo_{i:06d}",
                "samples": int(ep.actions.shape[0]),
                "duration_s": float(ep.timestamps[-1] - ep.timestamps[0]),
                "trim_start_perf_ns": int(ep.trim_start_perf_ns),
                "trim_stop_perf_ns": int(ep.trim_stop_perf_ns),
                "external_frames_written": int(ep.actions.shape[0]),
                "wrist_frames_written": int(ep.actions.shape[0]),
            }
            for i, ep in enumerate(converted)
        ],
        "skipped_complete_episodes": skipped_complete,
        "total_samples": int(sum(ep.actions.shape[0] for ep in converted)),
        "action_dim": int(converted[0].actions.shape[1]),
    }
    with (output_root / "conversion_report.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    if args.config_out:
        write_run_config(
            args.config_out.resolve(),
            output_root=output_root,
            image_size=int(args.image_size),
            task_slug=str(args.task_slug),
            force_window=force_window,
            force_dim=force_dim,
            rotation_encoding=str(args.rotation_encoding),
            has_gripper=bool(dataset_has_gripper),
        )
        report["config_out"] = str(args.config_out.resolve())

    return report


def main() -> None:
    args = parse_args()
    report = convert_batch(args)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
