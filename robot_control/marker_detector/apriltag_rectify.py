"""AprilTag-based whiteboard rectification helpers.

The tag ids are assumed to sit at the four rectangle corners.  The default
order matches the current D435 setup:

    0 ---- 3
    |      |
    2 ---- 1

So edges 0-3 and 2-1 are the board width, and edges 0-2 and 3-1 are the
board height.  Rectification uses the outer tag rectangle by default, using the
red/green tag-axis corner convention from the current setup.
"""

from __future__ import annotations

import cv2
import numpy as np


DEFAULT_TAG_IDS = (0, 1, 2, 3)
DEFAULT_BOARD_ORDER = (0, 3, 1, 2)  # top-left, top-right, bottom-right, bottom-left
DEFAULT_BOARD_WIDTH_CM = 27.0
DEFAULT_BOARD_HEIGHT_CM = 36.0
OUTER_CORNER_BY_TAG_ID = {
    0: 0,
    1: 2,
    2: 1,
    3: 3,
}


def make_pupil_detector(nthreads: int = 2):
    try:
        from pupil_apriltags import Detector
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "pupil-apriltags is not installed. Install it in the RealSense env with: "
            "/home/msc/miniconda3/bin/conda run -n fanuc-realsense "
            "python -m pip install pupil-apriltags"
        ) from exc
    return Detector(
        families="tag36h11",
        nthreads=max(1, int(nthreads)),
        quad_decimate=1.0,
        quad_sigma=0.0,
        refine_edges=1,
        decode_sharpening=0.25,
        debug=0,
    )


def tag_board_corners_from_image(
    image_bgr: np.ndarray,
    *,
    valid_ids: tuple[int, ...] = DEFAULT_TAG_IDS,
    board_order: tuple[int, int, int, int] = DEFAULT_BOARD_ORDER,
    pupil_nthreads: int = 2,
) -> tuple[np.ndarray, dict[str, object]]:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    valid_set = set(valid_ids)
    detections = detect_tags_pupil(gray, valid_set, pupil_nthreads=pupil_nthreads)

    missing = [tag_id for tag_id in board_order if tag_id not in detections]
    if missing:
        found = sorted(detections)
        raise RuntimeError(f"AprilTag board detection incomplete: found={found}, missing={missing}")

    board_points = np.asarray(
        [
            select_board_point(
                np.asarray(detections[tag_id]["corners_px"], dtype=np.float32),
                tag_id=tag_id,
                corner_position=index,
            )
            for index, tag_id in enumerate(board_order)
        ],
        dtype=np.float32,
    )
    payload = {
        "method": "apriltag36h11_corner_rectification",
        "detector_backend": "pupil",
        "board_order_tl_tr_br_bl": list(board_order),
        "tag_ids": list(valid_ids),
        "tag_corner_mode": "outer",
        "rectification_points_px": board_points.astype(float).tolist(),
        "detections": {
            str(tag_id): {
                "center_px": np.asarray(det["center_px"], dtype=float).tolist(),
                "corners_px": np.asarray(det["corners_px"], dtype=float).tolist(),
                "source": str(det["source"]),
            }
            for tag_id, det in detections.items()
        },
    }
    return board_points, payload


def tag_centers_from_image(
    image_bgr: np.ndarray,
    *,
    valid_ids: tuple[int, ...] = DEFAULT_TAG_IDS,
    board_order: tuple[int, int, int, int] = DEFAULT_BOARD_ORDER,
    pupil_nthreads: int = 2,
) -> tuple[np.ndarray, dict[str, object]]:
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    detections = detect_tags_pupil(gray, set(valid_ids), pupil_nthreads=pupil_nthreads)
    missing = [tag_id for tag_id in board_order if tag_id not in detections]
    if missing:
        found = sorted(detections)
        raise RuntimeError(f"AprilTag board detection incomplete: found={found}, missing={missing}")

    centers = np.asarray(
        [detections[tag_id]["center_px"] for tag_id in board_order],
        dtype=np.float32,
    )
    payload = {
        "method": "apriltag36h11_center_rectification",
        "detector_backend": "pupil",
        "board_order_tl_tr_br_bl": list(board_order),
        "tag_ids": list(valid_ids),
        "tag_corner_mode": "center",
        "rectification_points_px": centers.astype(float).tolist(),
        "detections": {
            str(tag_id): {
                "center_px": np.asarray(det["center_px"], dtype=float).tolist(),
                "corners_px": np.asarray(det["corners_px"], dtype=float).tolist(),
                "source": str(det["source"]),
            }
            for tag_id, det in detections.items()
        },
    }
    return centers, payload


def detect_tags_pupil(
    gray: np.ndarray,
    valid_ids: set[int],
    *,
    pupil_nthreads: int,
) -> dict[int, dict[str, object]]:
    detector = make_pupil_detector(nthreads=pupil_nthreads)
    detections: dict[int, dict[str, object]] = {}
    for detection in detector.detect(gray, estimate_tag_pose=False):
        tag_id = int(detection.tag_id)
        if tag_id not in valid_ids:
            continue
        tag_corners = np.asarray(detection.corners, dtype=np.float32).reshape(4, 2)
        detections[tag_id] = {
            "center_px": np.asarray(detection.center, dtype=np.float32).reshape(2),
            "corners_px": tag_corners,
            "source": "pupil",
            "decision_margin": float(detection.decision_margin),
            "hamming": int(detection.hamming),
        }
    return detections


def select_board_point(
    tag_corners: np.ndarray,
    *,
    tag_id: int,
    corner_position: int,
) -> np.ndarray:
    _ = corner_position
    try:
        return tag_corners[OUTER_CORNER_BY_TAG_ID[int(tag_id)]]
    except KeyError as exc:
        raise ValueError(f"outer rectangle mode only supports tag ids 0,1,2,3; got {tag_id}") from exc


def warp_tag_board(
    image_bgr: np.ndarray,
    corners_tl_tr_br_bl: np.ndarray,
    *,
    board_width_cm: float = DEFAULT_BOARD_WIDTH_CM,
    board_height_cm: float = DEFAULT_BOARD_HEIGHT_CM,
    pixels_per_cm: float = 20.0,
) -> np.ndarray:
    width = max(1, int(round(board_width_cm * pixels_per_cm)))
    height = max(1, int(round(board_height_cm * pixels_per_cm)))
    target = np.float32(
        [
            [0, 0],
            [width - 1, 0],
            [width - 1, height - 1],
            [0, height - 1],
        ]
    )
    transform = cv2.getPerspectiveTransform(corners_tl_tr_br_bl.astype(np.float32), target)
    return cv2.warpPerspective(image_bgr, transform, (width, height))


def draw_apriltag_board_overlay(
    image_bgr: np.ndarray,
    corners_tl_tr_br_bl: np.ndarray,
    debug_path,
    *,
    board_order: tuple[int, int, int, int] = DEFAULT_BOARD_ORDER,
) -> None:
    debug = image_bgr.copy()
    points = corners_tl_tr_br_bl.astype(np.int32)
    cv2.polylines(debug, [points.reshape(-1, 1, 2)], True, (0, 0, 255), 2, cv2.LINE_AA)
    for tag_id, (x, y) in zip(board_order, points):
        cv2.circle(debug, (int(x), int(y)), 6, (0, 255, 255), -1, lineType=cv2.LINE_AA)
        cv2.putText(
            debug,
            str(tag_id),
            (int(x) + 8, int(y) - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
    cv2.imwrite(str(debug_path), debug)
