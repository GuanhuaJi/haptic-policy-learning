#!/usr/bin/env python3
"""Live D435 viewer that grades a whiteboard hollow square.

Keys:
  q / ESC  quit
  c        force whiteboard corner re-detection
  s        save the current viewer image into marker_detector/snapshots
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from extract_whiteboard_square import (
    crop_inset,
    draw_square_score_overlay,
    extract_marker_mask,
    parse_corners,
    score_square,
    score_corner_candidate,
    warp_whiteboard,
)
from apriltag_rectify import (
    DEFAULT_BOARD_HEIGHT_CM,
    DEFAULT_BOARD_ORDER,
    DEFAULT_BOARD_WIDTH_CM,
    tag_board_corners_from_image,
)


COLOR_WIDTH = 640
COLOR_HEIGHT = 480
COLOR_FPS = 30
D435_MODEL_TOKEN = "D435"


def import_realsense():
    try:
        import pyrealsense2 as rs
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "live_square_grader.py needs pyrealsense2. Run it in the RealSense "
            "environment, for example: conda run -n fanuc-realsense python "
            "marker_detector/live_square_grader.py"
        ) from exc
    return rs


@dataclass
class GradeResult:
    raw_frame: np.ndarray
    corrected_overlay: np.ndarray | None
    corners: np.ndarray | None
    board_score: float | None
    square_score: dict[str, object] | None
    error: str | None
    grade_ms: float
    frame_index: int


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


def start_d435(serial: str | None):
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
    pipeline.start(config)
    return pipeline, name, device_serial


def put_panel_text(
    panel: np.ndarray,
    lines: list[tuple[str, tuple[int, int, int]]],
    x: int = 18,
    y: int = 28,
    line_height: int = 25,
) -> None:
    for index, (text, color) in enumerate(lines):
        cv2.putText(
            panel,
            text,
            (x, y + index * line_height),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            color,
            1,
            cv2.LINE_AA,
        )


def score_to_lines(result: GradeResult, stream_fps: float) -> list[tuple[str, tuple[int, int, int]]]:
    white = (245, 245, 245)
    green = (80, 230, 120)
    yellow = (80, 220, 255)
    red = (80, 80, 255)
    gray = (170, 170, 170)

    lines: list[tuple[str, tuple[int, int, int]]] = [
        ("D435 whiteboard square grading", white),
        (f"stream fps: {stream_fps:5.1f}", gray),
        (f"grade time: {result.grade_ms:5.1f} ms", gray),
        (f"frame: {result.frame_index}", gray),
        ("", white),
    ]

    if result.error:
        lines.extend(
            [
                ("status: FAIL", red),
                (result.error[:54], red),
                ("", white),
                ("q/ESC quit | c redetect | s snapshot", gray),
            ]
        )
        return lines

    lines.append(("status: OK", green))
    if result.board_score is not None:
        lines.append((f"whiteboard score: {result.board_score:7.2f}", white))

    square = None if result.square_score is None else result.square_score["square"]  # type: ignore[index]
    if square is None:
        lines.append(("square: no score", yellow))
    else:
        combined = float(square["combined_score"])  # type: ignore[index]
        closure_score = float(square["closure_score"])  # type: ignore[index]
        straightness = float(square["edge_straightness_score"])  # type: ignore[index]
        aspect_score = float(square["aspect_score"])  # type: ignore[index]
        gap_count = int(square["gap_count"])  # type: ignore[index]
        max_gap = float(square["max_gap_px"])  # type: ignore[index]
        width = square["stroke_width_consistency"]  # type: ignore[index]
        center = square["center_px"]  # type: ignore[index]
        lines.extend(
            [
                (f"square combined: {combined:6.2f}", green if combined >= 70 else yellow),
                (f"closure score:   {closure_score:6.2f}", white),
                (f"straight score:  {straightness:6.2f}", white),
                (f"aspect score:    {aspect_score:6.2f}", white),
                (f"gaps / max gap:  {gap_count:d} / {max_gap:.1f}px", white),
                (f"width score:     {float(width['score']):6.2f}", white),  # type: ignore[index]
                (
                    f"width mean/std: {float(width['mean_width_px']):.2f}/"
                    f"{float(width['std_width_px']):.2f}px",
                    white,
                ),
                (
                    f"center:         ({float(center[0]):.1f}, {float(center[1]):.1f})",
                    white,
                ),
                (
                    f"box w/h:        {float(square['width_px']):.1f}/"  # type: ignore[index]
                    f"{float(square['height_px']):.1f}px",
                    white,
                ),
            ]
        )

    lines.extend(
        [
            ("", white),
            ("q/ESC quit | c redetect | s snapshot", gray),
        ]
    )
    return lines


def fit_thumbnail(image: np.ndarray, width: int, height: int) -> np.ndarray:
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    src_h, src_w = image.shape[:2]
    scale = min(width / src_w, height / src_h)
    dst_w = max(1, int(src_w * scale))
    dst_h = max(1, int(src_h * scale))
    resized = cv2.resize(image, (dst_w, dst_h), interpolation=cv2.INTER_AREA)
    x = (width - dst_w) // 2
    y = (height - dst_h) // 2
    canvas[y : y + dst_h, x : x + dst_w] = resized
    return canvas


def build_viewer_image(result: GradeResult, stream_fps: float) -> np.ndarray:
    raw = result.raw_frame.copy()
    if result.corners is not None:
        polygon = result.corners.astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(raw, [polygon], True, (0, 255, 0), 2)

    panel_width = 520
    panel = np.zeros((raw.shape[0], panel_width, 3), dtype=np.uint8)
    panel[:, :] = (28, 28, 28)
    put_panel_text(panel, score_to_lines(result, stream_fps))

    return np.hstack([raw, panel])


def grade_frame(
    frame: np.ndarray,
    args: argparse.Namespace,
    corners: np.ndarray | None,
    force_redetect: bool,
    frame_index: int,
) -> tuple[GradeResult, np.ndarray | None]:
    start = time.perf_counter()
    used_corners = corners
    corrected_overlay = None
    board_score = None
    square_score = None
    error = None

    try:
        if args.corners is not None:
            used_corners = args.corners
        else:
            used_corners, _tag_payload = tag_board_corners_from_image(
                frame,
                board_order=DEFAULT_BOARD_ORDER,
            )

        board_score = score_corner_candidate(frame, used_corners)
        corrected = crop_inset(
            warp_whiteboard(
                frame,
                used_corners,
                board_width_cm=args.board_width_cm,
                board_height_cm=args.board_height_cm,
                pixels_per_cm=args.pixels_per_cm,
            ),
            args.inset,
        )
        mask = extract_marker_mask(
            corrected,
            dark_threshold=args.dark_threshold,
            margin_x=args.margin_x,
            margin_y=args.margin_y,
        )
        square_score = score_square(mask, min_area=args.min_area)
        corrected_overlay = draw_square_score_overlay(corrected, mask, square_score)
    except Exception as exc:  # Keep the viewer alive while tuning lighting/corners.
        error = str(exc)

    grade_ms = (time.perf_counter() - start) * 1000.0
    return (
        GradeResult(
            raw_frame=frame,
            corrected_overlay=corrected_overlay,
            corners=used_corners,
            board_score=board_score,
            square_score=square_score,
            error=error,
            grade_ms=grade_ms,
            frame_index=frame_index,
        ),
        used_corners if error is None else corners,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Read D435 color stream and continuously grade a whiteboard hollow square."
    )
    parser.add_argument("--serial", help="Optional D435 serial number")
    parser.add_argument(
        "--corners",
        type=parse_corners,
        help=(
            "Optional fixed whiteboard corners as top-left,top-right,bottom-right,bottom-left: "
            "x,y:x,y:x,y:x,y"
        ),
    )
    parser.add_argument("--inset", type=int, default=0)
    parser.add_argument("--board-width-cm", type=float, default=DEFAULT_BOARD_WIDTH_CM)
    parser.add_argument("--board-height-cm", type=float, default=DEFAULT_BOARD_HEIGHT_CM)
    parser.add_argument("--pixels-per-cm", type=float, default=20.0)
    parser.add_argument("--dark-threshold", type=int, default=90)
    parser.add_argument("--min-area", type=int, default=300)
    parser.add_argument("--margin-x", type=int, default=40)
    parser.add_argument("--margin-y", type=int, default=40)
    parser.add_argument(
        "--grade-every-frames",
        type=int,
        default=3,
        help="Run square grading every N frames; viewer still updates every frame.",
    )
    parser.add_argument(
        "--redetect-every-frames",
        type=int,
        default=90,
        help="Auto re-detect whiteboard corners every N frames when --corners is not set.",
    )
    args = parser.parse_args()

    pipeline, name, serial = start_d435(args.serial)
    print(f"[square-grader] opened {name} serial={serial} at {COLOR_WIDTH}x{COLOR_HEIGHT}@{COLOR_FPS}")

    window = "D435 whiteboard square grader"
    corrected_window = "corrected whiteboard square"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(window, COLOR_WIDTH + 520, COLOR_HEIGHT)
    cv2.namedWindow(corrected_window, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(corrected_window, 420, 540)

    snapshots_dir = Path(__file__).resolve().parent / "snapshots"
    corners: np.ndarray | None = args.corners
    latest_result: GradeResult | None = None
    latest_view: np.ndarray | None = None
    force_redetect = False
    frame_index = 0
    fps_count = 0
    fps_time = time.perf_counter()
    stream_fps = 0.0

    try:
        while True:
            ok, frames = pipeline.try_wait_for_frames(1)
            if ok:
                color_frame = frames.get_color_frame()
                if color_frame:
                    frame = np.asanyarray(color_frame.get_data()).copy()
                    frame_index += 1
                    fps_count += 1

                    now = time.perf_counter()
                    if now - fps_time >= 1.0:
                        stream_fps = fps_count / (now - fps_time)
                        fps_count = 0
                        fps_time = now

                    should_grade = (
                        latest_result is None
                        or frame_index % max(1, args.grade_every_frames) == 0
                        or force_redetect
                    )
                    should_redetect = (
                        args.corners is None
                        and args.redetect_every_frames > 0
                        and frame_index % args.redetect_every_frames == 0
                    )
                    if should_grade:
                        latest_result, corners = grade_frame(
                            frame,
                            args,
                            corners,
                            force_redetect or should_redetect,
                            frame_index,
                        )
                        force_redetect = False
                    elif latest_result is not None:
                        latest_result.raw_frame = frame
                        latest_result.frame_index = frame_index

                    if latest_result is not None:
                        latest_view = build_viewer_image(latest_result, stream_fps)
                        cv2.imshow(window, latest_view)
                        if latest_result.corrected_overlay is not None:
                            cv2.imshow(
                                corrected_window,
                                fit_thumbnail(latest_result.corrected_overlay, 420, 540),
                            )

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("c"):
                force_redetect = True
                print("[square-grader] forcing whiteboard corner re-detection")
            elif key == ord("s") and latest_view is not None:
                snapshots_dir.mkdir(parents=True, exist_ok=True)
                path = snapshots_dir / f"square_grader_{datetime.now().strftime('%Y%m%d-%H%M%S')}.png"
                cv2.imwrite(str(path), latest_view)
                print(f"[square-grader] saved {path}")
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
