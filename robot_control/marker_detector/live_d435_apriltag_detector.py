#!/usr/bin/env python3
"""Live D435 AprilTag detector for whiteboard corner tags.

Detects AprilTag 36h11 tags with ids 0..3 from the D435 color stream.
Tag size is 30 mm by default. The viewer overlays tag corners, ids, pose axes,
and a whiteboard quadrilateral when all four tags are visible.

Keys:
  q / ESC  quit
  s        save current annotated frame into marker_detector/snapshots
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

try:
    from marker_detector.apriltag_rectify import (
        DEFAULT_BOARD_HEIGHT_CM,
        DEFAULT_BOARD_WIDTH_CM,
        make_pupil_detector,
        select_board_point,
        warp_tag_board,
    )
except ModuleNotFoundError:
    from apriltag_rectify import (  # type: ignore[no-redef]
        DEFAULT_BOARD_HEIGHT_CM,
        DEFAULT_BOARD_WIDTH_CM,
        make_pupil_detector,
        select_board_point,
        warp_tag_board,
    )


COLOR_WIDTH = 640
COLOR_HEIGHT = 480
COLOR_FPS = 30
D435_MODEL_TOKEN = "D435"
DEFAULT_TAG_IDS = (0, 1, 2, 3)
DEFAULT_BOARD_ORDER = (0, 3, 1, 2)


def import_realsense():
    try:
        import pyrealsense2 as rs
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "live_d435_apriltag_detector.py needs pyrealsense2. Run it in the "
            "RealSense environment, for example: conda run -n fanuc-realsense "
            "python marker_detector/live_d435_apriltag_detector.py"
        ) from exc
    return rs


@dataclass
class CameraInfo:
    name: str
    serial: str
    camera_matrix: np.ndarray
    dist_coeffs: np.ndarray


@dataclass
class TagDetection:
    tag_id: int
    corners: np.ndarray
    center_px: tuple[float, float]
    rvec: np.ndarray | None
    tvec: np.ndarray | None
    reprojection_error_px: float | None
    source: str = "decoded"


def find_realsense_device(model_token: str, serial_override: str | None) -> tuple[str, str]:
    rs = import_realsense()
    context = rs.context()
    devices = []
    for device in context.query_devices():
        name = device.get_info(rs.camera_info.name)
        serial = device.get_info(rs.camera_info.serial_number)
        devices.append((name, serial))

    if serial_override:
        for name, serial in devices:
            if serial == serial_override:
                return name, serial
        raise RuntimeError(f"Could not find RealSense serial {serial_override}")

    for name, serial in devices:
        if model_token.lower() in name.lower():
            return name, serial

    available = ", ".join(f"{name} serial={serial}" for name, serial in devices) or "none"
    raise RuntimeError(
        f"Could not find RealSense camera containing '{model_token}'. "
        f"Available devices: {available}"
    )


def start_d435(serial: str | None) -> tuple[object, CameraInfo]:
    rs = import_realsense()
    name, device_serial = find_realsense_device(D435_MODEL_TOKEN, serial)

    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_device(device_serial)
    config.enable_stream(
        rs.stream.color,
        COLOR_WIDTH,
        COLOR_HEIGHT,
        rs.format.bgr8,
        COLOR_FPS,
    )
    profile = pipeline.start(config)
    stream_profile = profile.get_stream(rs.stream.color).as_video_stream_profile()
    intr = stream_profile.get_intrinsics()
    camera_matrix = np.asarray(
        [
            [intr.fx, 0.0, intr.ppx],
            [0.0, intr.fy, intr.ppy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    dist_coeffs = np.asarray(intr.coeffs, dtype=np.float64).reshape(-1, 1)
    return pipeline, CameraInfo(name, device_serial, camera_matrix, dist_coeffs)


def tag_object_points(tag_size_m: float) -> np.ndarray:
    half = float(tag_size_m) / 2.0
    # OpenCV aruco corner order is top-left, top-right, bottom-right,
    # bottom-left in image coordinates. This object frame uses x right,
    # y down, z out of the tag plane toward the camera convention given by
    # solvePnP's camera-frame transform.
    return np.asarray(
        [
            [-half, -half, 0.0],
            [half, -half, 0.0],
            [half, half, 0.0],
            [-half, half, 0.0],
        ],
        dtype=np.float64,
    )


def detect_tags(
    frame_bgr: np.ndarray,
    detector,
    valid_ids: set[int],
    board_order: tuple[int, int, int, int],
    object_points: np.ndarray,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
    tag_size_m: float,
) -> dict[int, TagDetection]:
    _ = board_order, object_points, dist_coeffs
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    detections: dict[int, TagDetection] = {}
    fx = float(camera_matrix[0, 0])
    fy = float(camera_matrix[1, 1])
    cx = float(camera_matrix[0, 2])
    cy = float(camera_matrix[1, 2])
    for detection in detector.detect(
        gray,
        estimate_tag_pose=True,
        camera_params=(fx, fy, cx, cy),
        tag_size=tag_size_m,
    ):
        tag_id = int(detection.tag_id)
        if tag_id not in valid_ids:
            continue
        tag_corners = np.asarray(detection.corners, dtype=np.float32).reshape(4, 2)
        center = tuple(np.asarray(detection.center, dtype=float).reshape(2))
        rvec = None
        tvec = None
        error = None
        if getattr(detection, "pose_R", None) is not None and getattr(detection, "pose_t", None) is not None:
            rvec, _ = cv2.Rodrigues(np.asarray(detection.pose_R, dtype=np.float64))
            tvec = np.asarray(detection.pose_t, dtype=np.float64).reshape(3, 1)
            error = float(getattr(detection, "pose_err", 0.0))
        detections[tag_id] = TagDetection(
            tag_id=tag_id,
            corners=tag_corners,
            center_px=center,
            rvec=rvec,
            tvec=tvec,
            reprojection_error_px=error,
            source="pupil",
        )
    return detections


def draw_tag(
    image: np.ndarray,
    detection: TagDetection,
    camera_matrix: np.ndarray,
    dist_coeffs: np.ndarray,
    axis_length_m: float,
) -> None:
    corners = detection.corners.astype(np.int32)
    color = (60, 220, 80)
    cv2.polylines(image, [corners.reshape(-1, 1, 2)], True, color, 2, cv2.LINE_AA)
    for idx, point in enumerate(corners):
        cv2.circle(image, tuple(point), 4, (0, 255, 255), -1, lineType=cv2.LINE_AA)
        cv2.putText(
            image,
            str(idx),
            (int(point[0]) + 5, int(point[1]) - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )

    cx, cy = detection.center_px
    distance_text = ""
    if detection.tvec is not None:
        tvec = detection.tvec.reshape(3)
        distance_m = float(np.linalg.norm(tvec))
        distance_text = f" z={float(tvec[2]):.3f}m d={distance_m:.3f}m"
    source_text = "" if detection.source == "pupil" else " fallback"
    cv2.putText(
        image,
        f"id {detection.tag_id}{source_text}{distance_text}",
        (int(cx) + 8, int(cy) - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.circle(image, (int(cx), int(cy)), 4, (255, 0, 255), -1, cv2.LINE_AA)

    if detection.rvec is not None and detection.tvec is not None:
        cv2.drawFrameAxes(
            image,
            camera_matrix,
            dist_coeffs,
            detection.rvec,
            detection.tvec,
            axis_length_m,
            2,
        )


def draw_board_outline(
    image: np.ndarray,
    detections: dict[int, TagDetection],
    board_order: tuple[int, int, int, int],
) -> None:
    if not all(tag_id in detections for tag_id in board_order):
        return
    centers = np.asarray([detections[tag_id].center_px for tag_id in board_order], dtype=np.float32)
    polygon = centers.astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(image, [polygon], True, (255, 180, 40), 2, cv2.LINE_AA)
    for tag_id, center in zip(board_order, centers):
        cv2.putText(
            image,
            f"{tag_id}",
            (int(center[0]) - 8, int(center[1]) + 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 180, 40),
            2,
            cv2.LINE_AA,
        )


def rectified_board_from_detections(
    image: np.ndarray,
    detections: dict[int, TagDetection],
    board_order: tuple[int, int, int, int],
    *,
    board_width_cm: float,
    board_height_cm: float,
    pixels_per_cm: float,
    tag_corner_mode: str,
) -> np.ndarray | None:
    _ = tag_corner_mode
    if not all(tag_id in detections for tag_id in board_order):
        return None
    corners = np.asarray(
        [
            select_board_point(
                detections[tag_id].corners,
                tag_id=tag_id,
                corner_position=index,
            )
            for index, tag_id in enumerate(board_order)
        ],
        dtype=np.float32,
    )
    return warp_tag_board(
        image,
        corners,
        board_width_cm=board_width_cm,
        board_height_cm=board_height_cm,
        pixels_per_cm=pixels_per_cm,
    )


def put_panel(frame: np.ndarray, detections: dict[int, TagDetection], fps: float, camera_info: CameraInfo) -> np.ndarray:
    panel_w = 360
    output = np.zeros((frame.shape[0], frame.shape[1] + panel_w, 3), dtype=np.uint8)
    output[:, : frame.shape[1]] = frame
    panel = output[:, frame.shape[1] :]
    panel[:] = (22, 22, 22)

    white = (245, 245, 245)
    gray = (170, 170, 170)
    green = (80, 230, 120)
    yellow = (80, 220, 255)
    red = (80, 80, 255)

    lines: list[tuple[str, tuple[int, int, int]]] = [
        ("D435 AprilTag 36h11", white),
        (f"serial: {camera_info.serial}", gray),
        (f"fps: {fps:.1f}", gray),
        (f"detected ids: {sorted(detections)}", green if len(detections) == 4 else yellow),
        ("", white),
    ]
    for tag_id in DEFAULT_TAG_IDS:
        det = detections.get(tag_id)
        if det is None:
            lines.append((f"id {tag_id}: missing", red))
            continue
        cx, cy = det.center_px
        if det.tvec is None:
            lines.append((f"id {tag_id}: ({cx:.1f}, {cy:.1f}) pose fail", yellow))
            continue
        source = det.source
        t = det.tvec.reshape(3)
        err = det.reprojection_error_px
        lines.append((f"id {tag_id}: u={cx:.1f} v={cy:.1f} {source}", white))
        lines.append((f"      xyz=({t[0]:+.3f},{t[1]:+.3f},{t[2]:+.3f})m", gray))
        lines.append((f"      reproj err={err:.2f}px", gray))

    lines.extend(
        [
            ("", white),
            ("q/ESC quit | s snapshot", gray),
        ]
    )

    y = 30
    for text, color in lines:
        cv2.putText(panel, text, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1, cv2.LINE_AA)
        y += 24
    return output


def save_snapshot(image: np.ndarray, detections: dict[int, TagDetection], output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    image_path = output_dir / f"apriltag36h11_{stamp}.png"
    json_path = output_dir / f"apriltag36h11_{stamp}.json"
    cv2.imwrite(str(image_path), image)
    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "detections": {
            str(tag_id): {
                "center_px": list(det.center_px),
                "corners_px": det.corners.tolist(),
                "tvec_m": None if det.tvec is None else det.tvec.reshape(3).tolist(),
                "rvec": None if det.rvec is None else det.rvec.reshape(3).tolist(),
                "reprojection_error_px": det.reprojection_error_px,
            }
            for tag_id, det in detections.items()
        },
    }
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return image_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Live D435 AprilTag 36h11 detector for ids 0..3.")
    parser.add_argument("--serial", help="optional D435 serial number")
    parser.add_argument("--tag-size-m", type=float, default=0.03, help="AprilTag side length in meters")
    parser.add_argument("--pupil-nthreads", type=int, default=2, help="worker threads for pupil-apriltags")
    parser.add_argument("--ids", default="0,1,2,3", help="comma-separated tag ids to show")
    parser.add_argument(
        "--board-order",
        default="0,3,1,2",
        help="clockwise corner ids as top-left,top-right,bottom-right,bottom-left",
    )
    parser.add_argument("--axis-length-m", type=float, default=0.03, help="drawn pose axis length in meters")
    parser.add_argument(
        "--board-width-cm",
        type=float,
        default=DEFAULT_BOARD_WIDTH_CM,
        help="physical width for rectified tag-bounded board; default matches edges 0-3 and 2-1",
    )
    parser.add_argument(
        "--board-height-cm",
        type=float,
        default=DEFAULT_BOARD_HEIGHT_CM,
        help="physical height for rectified tag-bounded board; default matches edges 0-2 and 3-1",
    )
    parser.add_argument("--pixels-per-cm", type=float, default=20.0, help="rectified board output scale")
    parser.add_argument(
        "--snapshot-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "snapshots",
        help="directory for snapshots saved with key s",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    valid_ids = {int(part.strip()) for part in args.ids.split(",") if part.strip()}
    board_order = tuple(int(part.strip()) for part in args.board_order.split(",") if part.strip())
    if len(board_order) != 4:
        raise ValueError("--board-order must contain exactly four comma-separated ids")
    object_points = tag_object_points(args.tag_size_m)
    detector = make_pupil_detector(nthreads=args.pupil_nthreads)
    pipeline, camera_info = start_d435(args.serial)
    print(
        f"[apriltag] opened {camera_info.name} serial={camera_info.serial} "
        f"at {COLOR_WIDTH}x{COLOR_HEIGHT}@{COLOR_FPS}"
    )
    print(
        f"[apriltag] detecting tag36h11 ids={sorted(valid_ids)} "
        f"tag_size={args.tag_size_m:.3f}m backend=pupil"
    )
    print(f"[apriltag] board order TL,TR,BR,BL={board_order}")

    window = "D435 AprilTag 36h11 detector"
    rectified_window = "AprilTag rectified board"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, 1000, 600)
    cv2.namedWindow(rectified_window, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(rectified_window, 420, 560)

    frame_count = 0
    fps = 0.0
    fps_t0 = time.perf_counter()
    last_view = None
    last_rectified = None
    last_detections: dict[int, TagDetection] = {}
    try:
        while True:
            frames = pipeline.wait_for_frames()
            color_frame = frames.get_color_frame()
            if not color_frame:
                continue
            frame = np.asanyarray(color_frame.get_data())
            detections = detect_tags(
                frame,
                detector,
                valid_ids,
                board_order,  # type: ignore[arg-type]
                object_points,
                camera_info.camera_matrix,
                camera_info.dist_coeffs,
                args.tag_size_m,
            )
            annotated = frame.copy()
            for detection in detections.values():
                draw_tag(
                    annotated,
                    detection,
                    camera_info.camera_matrix,
                    camera_info.dist_coeffs,
                    args.axis_length_m,
                )
            draw_board_outline(annotated, detections, board_order)  # type: ignore[arg-type]
            rectified = rectified_board_from_detections(
                frame,
                detections,
                board_order,  # type: ignore[arg-type]
                board_width_cm=args.board_width_cm,
                board_height_cm=args.board_height_cm,
                pixels_per_cm=args.pixels_per_cm,
                tag_corner_mode="outer",
            )

            frame_count += 1
            now = time.perf_counter()
            if now - fps_t0 >= 1.0:
                fps = frame_count / (now - fps_t0)
                frame_count = 0
                fps_t0 = now

            view = put_panel(annotated, detections, fps, camera_info)
            cv2.imshow(window, view)
            if rectified is not None:
                cv2.imshow(rectified_window, rectified)
            last_view = view
            last_rectified = rectified
            last_detections = detections
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("s") and last_view is not None:
                path = save_snapshot(last_view, last_detections, args.snapshot_dir)
                if last_rectified is not None:
                    rectified_path = path.with_name(path.stem + "_rectified.png")
                    cv2.imwrite(str(rectified_path), last_rectified)
                print(f"[apriltag] saved snapshot {path}")
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
