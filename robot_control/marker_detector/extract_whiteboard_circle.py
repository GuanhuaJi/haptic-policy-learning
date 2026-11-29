#!/usr/bin/env python3
"""Extract a whiteboard image and score one hollow marker circle.

This is the circle-only companion to extract_whiteboard.py. It keeps the same
whiteboard corner detection and perspective correction flow, but replaces the
horizontal-line grouping/scoring with a single hollow-circle analysis.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path

import cv2
import numpy as np


def skeletonize_binary(binary: np.ndarray) -> np.ndarray:
    try:
        from skimage.morphology import skeletonize
    except ModuleNotFoundError:
        mask = binary.astype(np.uint8) * 255
        skeleton = np.zeros_like(mask)
        element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        while cv2.countNonZero(mask) > 0:
            opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, element)
            residue = cv2.subtract(mask, opened)
            skeleton = cv2.bitwise_or(skeleton, residue)
            mask = cv2.erode(mask, element)
        return skeleton > 0
    return skeletonize(binary)


def parse_corners(value: str) -> np.ndarray:
    """Parse corners formatted as x,y:x,y:x,y:x,y."""
    points = []
    for pair in value.split(":"):
        parts = pair.split(",")
        if len(parts) != 2:
            raise argparse.ArgumentTypeError("corners must look like x,y:x,y:x,y:x,y")
        try:
            points.append([float(parts[0]), float(parts[1])])
        except ValueError as exc:
            raise argparse.ArgumentTypeError("corner coordinates must be numbers") from exc

    if len(points) != 4:
        raise argparse.ArgumentTypeError("exactly four corners are required")
    return np.float32(points)


def normalize_line(segment: tuple[int, int, int, int]) -> np.ndarray:
    x1, y1, x2, y2 = map(float, segment)
    a = y1 - y2
    b = x2 - x1
    c = x1 * y2 - x2 * y1
    norm = math.hypot(a, b)
    if norm == 0:
        raise ValueError("zero-length line segment")
    a, b, c = a / norm, b / norm, c / norm
    if c > 0:
        a, b, c = -a, -b, -c
    return np.array([a, b, c], dtype=np.float32)


def line_intersection(line_a: np.ndarray, line_b: np.ndarray) -> np.ndarray | None:
    a1, b1, c1 = line_a
    a2, b2, c2 = line_b
    determinant = a1 * b2 - a2 * b1
    if abs(float(determinant)) < 1e-6:
        return None
    return np.array(
        [
            (b1 * c2 - b2 * c1) / determinant,
            (c1 * a2 - c2 * a1) / determinant,
        ],
        dtype=np.float32,
    )


def order_corners(points: list[np.ndarray] | np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float32)
    sums = points.sum(axis=1)
    diffs = np.diff(points, axis=1).ravel()
    return np.array(
        [
            points[np.argmin(sums)],
            points[np.argmin(diffs)],
            points[np.argmax(sums)],
            points[np.argmax(diffs)],
        ],
        dtype=np.float32,
    )


def score_corner_candidate(image: np.ndarray, corners: np.ndarray) -> float | None:
    height, width = image.shape[:2]
    if (
        np.any(corners[:, 0] < -100)
        or np.any(corners[:, 0] > width + 100)
        or np.any(corners[:, 1] < -100)
        or np.any(corners[:, 1] > height + 100)
    ):
        return None

    area = abs(cv2.contourArea(corners))
    image_area = width * height
    if area < 0.20 * image_area or area > 0.98 * image_area:
        return None
    if not cv2.isContourConvex(corners.astype(np.int32)):
        return None

    tl, tr, br, bl = corners
    board_width = max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))
    board_height = max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))
    aspect = board_height / max(board_width, 1.0)
    if aspect < 0.45 or aspect > 2.8:
        return None

    target = np.float32([[0, 0], [500, 0], [500, 700], [0, 700]])
    transform = cv2.getPerspectiveTransform(corners, target)
    warped = cv2.warpPerspective(image, transform, (501, 701))
    hsv = cv2.cvtColor(warped, cv2.COLOR_BGR2HSV)
    inner = hsv[40:-40, 40:-40]
    saturation = inner[:, :, 1]
    value = inner[:, :, 2]

    white_ratio = float(((saturation < 60) & (value > 100)).mean())
    dark_ratio = float((value < 50).mean())
    return (
        white_ratio * 100.0
        + float(value.mean()) / 20.0
        - float(saturation.mean()) / 8.0
        - dark_ratio * 80.0
        - min(abs(aspect - 1.42), abs(aspect - 0.70)) * 8.0
    )


def detect_whiteboard_corners(image: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 40, 120)
    min_length = max(70, int(min(width, height) * 0.18))
    hough_lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180,
        threshold=50,
        minLineLength=min_length,
        maxLineGap=max(35, int(min(width, height) * 0.08)),
    )
    if hough_lines is None:
        raise RuntimeError("Could not detect whiteboard edge candidates")

    candidates = []
    for raw_line in hough_lines[:, 0]:
        x1, y1, x2, y2 = map(int, raw_line)
        length = math.hypot(x2 - x1, y2 - y1)
        angle = math.degrees(math.atan2(y2 - y1, x2 - x1))
        if angle < -90:
            angle += 180
        if angle > 90:
            angle -= 180
        if length <= min_length:
            continue
        candidates.append(
            {
                "length": length,
                "angle": angle,
                "segment": (x1, y1, x2, y2),
                "line": normalize_line((x1, y1, x2, y2)),
            }
        )

    horizontal = [
        candidate for candidate in candidates if abs(float(candidate["angle"])) < 25
    ]
    vertical = [
        candidate for candidate in candidates if abs(float(candidate["angle"])) > 65
    ]
    margin_y = height * 0.08
    margin_x = width * 0.04
    top = sorted(
        [
            candidate
            for candidate in horizontal
            if margin_y < (candidate["segment"][1] + candidate["segment"][3]) / 2 < height * 0.45
        ],
        key=lambda candidate: -float(candidate["length"]),
    )[:12]
    bottom = sorted(
        [
            candidate
            for candidate in horizontal
            if height * 0.55 < (candidate["segment"][1] + candidate["segment"][3]) / 2 < height - margin_y * 0.3
        ],
        key=lambda candidate: -float(candidate["length"]),
    )[:12]
    left = sorted(
        [
            candidate
            for candidate in vertical
            if margin_x < (candidate["segment"][0] + candidate["segment"][2]) / 2 < width * 0.45
        ],
        key=lambda candidate: -float(candidate["length"]),
    )[:12]
    right = sorted(
        [
            candidate
            for candidate in vertical
            if width * 0.55 < (candidate["segment"][0] + candidate["segment"][2]) / 2 < width - margin_x
        ],
        key=lambda candidate: -float(candidate["length"]),
    )[:12]

    best: tuple[float, np.ndarray] | None = None
    for top_line, bottom_line, left_line, right_line in itertools.product(
        top, bottom, left, right
    ):
        intersections = [
            line_intersection(top_line["line"], left_line["line"]),
            line_intersection(top_line["line"], right_line["line"]),
            line_intersection(bottom_line["line"], right_line["line"]),
            line_intersection(bottom_line["line"], left_line["line"]),
        ]
        if any(point is None for point in intersections):
            continue

        corners = order_corners(intersections)  # type: ignore[arg-type]
        score = score_corner_candidate(image, corners)
        if score is not None and (best is None or score > best[0]):
            best = (score, corners)

    if best is None:
        raise RuntimeError("Could not find a valid whiteboard quadrilateral")
    return best[1]


def warp_whiteboard(
    image: np.ndarray,
    corners: np.ndarray,
    board_width_cm: float = 28.0,
    board_height_cm: float = 36.0,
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
    transform = cv2.getPerspectiveTransform(corners, target)
    return cv2.warpPerspective(image, transform, (width, height))


def crop_inset(image: np.ndarray, inset: int) -> np.ndarray:
    if inset <= 0:
        return image
    height, width = image.shape[:2]
    max_inset = min(width, height) // 2 - 1
    if inset > max_inset:
        raise ValueError(f"inset {inset} is too large for output size {width}x{height}")
    return image[inset : height - inset, inset : width - inset]


def extract_marker_mask(
    image: np.ndarray,
    dark_threshold: int,
    margin_x: int,
    margin_y: int,
) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape

    mask = cv2.inRange(gray, 0, dark_threshold)
    roi = np.zeros_like(mask)
    roi[margin_y : height - margin_y, margin_x : width - margin_x] = 255
    mask = cv2.bitwise_and(mask, roi)
    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
        iterations=1,
    )
    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)),
        iterations=1,
    )
    return mask


def score_stroke_width(mask: np.ndarray) -> dict[str, float | int]:
    binary = mask > 0
    skeleton = skeletonize_binary(binary)
    distance = cv2.distanceTransform(binary.astype(np.uint8), cv2.DIST_L2, 5)
    widths = distance[skeleton] * 2.0
    widths = widths[widths > 0]

    if widths.size == 0:
        return {
            "score": 0.0,
            "mean_width_px": 0.0,
            "std_width_px": 0.0,
            "coefficient_of_variation": 1.0,
            "sample_count": 0,
        }

    mean_width = float(np.mean(widths))
    std_width = float(np.std(widths))
    coefficient = std_width / mean_width if mean_width else 1.0
    score = 100.0 * max(0.0, 1.0 - coefficient / 0.45)
    return {
        "score": round(score, 2),
        "mean_width_px": round(mean_width, 2),
        "std_width_px": round(std_width, 2),
        "coefficient_of_variation": round(float(coefficient), 4),
        "sample_count": int(widths.size),
    }


def longest_empty_angle_run(occupied: np.ndarray) -> int:
    if bool(np.all(occupied)):
        return 0
    doubled = np.concatenate([occupied, occupied])
    best = 0
    current = 0
    for value in doubled:
        if not value:
            current += 1
            best = max(best, current)
        else:
            current = 0
    return min(best, occupied.size)


def score_circle(mask: np.ndarray, min_area: int) -> dict[str, object]:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if count <= 1:
        raise RuntimeError("Could not find dark circle pixels")

    kept = np.zeros_like(mask)
    components = []
    for label in range(1, count):
        x, y, width, height, area = stats[label]
        if area < min_area:
            continue
        component = ((labels == label).astype(np.uint8)) * 255
        kept = cv2.bitwise_or(kept, component)
        components.append(
            {
                "label": int(label),
                "box": [int(x), int(y), int(width), int(height)],
                "area_px": int(area),
            }
        )

    if not components:
        raise RuntimeError(f"Could not find a circle component with area >= {min_area}")

    binary = kept > 0
    skeleton = skeletonize_binary(binary)
    ys, xs = np.nonzero(skeleton)
    if xs.size < 20:
        raise RuntimeError("Not enough skeleton pixels to score a circle")

    points = np.column_stack([xs.astype(np.float32), ys.astype(np.float32)])
    center = points.mean(axis=0)
    radii = np.linalg.norm(points - center, axis=1)
    mean_radius = float(np.mean(radii))
    std_radius = float(np.std(radii))
    radius_cv = std_radius / mean_radius if mean_radius else 1.0
    radius_score = 100.0 * max(0.0, 1.0 - radius_cv / 0.18)

    angles = (np.degrees(np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])) + 360.0) % 360.0
    bin_count = 72
    angle_bins = np.floor(angles / (360.0 / bin_count)).astype(np.int32)
    occupied = np.zeros(bin_count, dtype=bool)
    occupied[angle_bins] = True
    coverage = float(occupied.mean())
    max_gap_bins = longest_empty_angle_run(occupied)
    max_gap_deg = max_gap_bins * (360.0 / bin_count)
    closure_score = 100.0 * max(0.0, 1.0 - max_gap_deg / 120.0) * coverage

    contours, _ = cv2.findContours(kept, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour_area = float(sum(cv2.contourArea(contour) for contour in contours))
    contour_perimeter = float(sum(cv2.arcLength(contour, True) for contour in contours))
    circularity = 0.0
    if contour_perimeter > 0:
        circularity = 4.0 * math.pi * contour_area / (contour_perimeter * contour_perimeter)

    width_score = score_stroke_width(kept)
    combined_score = (
        0.40 * radius_score
        + 0.35 * closure_score
        + 0.25 * float(width_score["score"])
    )

    x, y, width, height = cv2.boundingRect(kept)
    return {
        "method": "circle skeleton radius consistency + angular closure + stroke width consistency",
        "score_meaning": "higher is better; radius score measures circular shape, closure score penalizes missing angular arcs",
        "circle": {
            "box": [int(x), int(y), int(width), int(height)],
            "center_px": [round(float(center[0]), 2), round(float(center[1]), 2)],
            "mean_radius_px": round(mean_radius, 2),
            "std_radius_px": round(std_radius, 2),
            "radius_coefficient_of_variation": round(radius_cv, 4),
            "radius_consistency_score": round(radius_score, 2),
            "angular_coverage": round(coverage, 4),
            "max_gap_deg": round(max_gap_deg, 2),
            "closure_score": round(closure_score, 2),
            "contour_circularity": round(float(circularity), 4),
            "stroke_width_consistency": width_score,
            "combined_score": round(combined_score, 2),
        },
        "components_used": components,
    }


def overlay_mask_red(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    overlay = image.copy()
    red = np.zeros_like(overlay)
    red[:, :, 2] = 255
    selected = mask > 0
    overlay[selected] = (overlay[selected] * 0.15 + red[selected] * 0.85).astype(np.uint8)
    return overlay


def draw_circle_score_overlay(image: np.ndarray, mask: np.ndarray, score: dict[str, object]) -> np.ndarray:
    overlay = overlay_mask_red(image, mask)
    circle = score["circle"]  # type: ignore[index]
    center = circle["center_px"]  # type: ignore[index]
    radius = float(circle["mean_radius_px"])  # type: ignore[index]
    center_xy = (int(round(center[0])), int(round(center[1])))  # type: ignore[index]
    cv2.circle(overlay, center_xy, int(round(radius)), (0, 255, 0), 2)
    cv2.circle(overlay, center_xy, 4, (255, 0, 0), -1)
    return overlay


def write_debug_overlay(image: np.ndarray, corners: np.ndarray, output_path: Path) -> None:
    debug = image.copy()
    polygon = corners.astype(np.int32).reshape((-1, 1, 2))
    cv2.polylines(debug, [polygon], True, (0, 0, 255), 4)
    for index, (x, y) in enumerate(corners.astype(int), start=1):
        cv2.circle(debug, (x, y), 8, (0, 255, 0), -1)
        cv2.putText(
            debug,
            str(index),
            (x + 10, y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
    cv2.imwrite(str(output_path), debug)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Perspective-correct a whiteboard image and score one hollow marker circle."
    )
    parser.add_argument("input", type=Path, help="Input image path")
    parser.add_argument("output", type=Path, help="Output corrected-whiteboard image path")
    parser.add_argument(
        "--corners",
        type=parse_corners,
        help=(
            "Override automatic corner detection as top-left,top-right,bottom-right,bottom-left: "
            "x,y:x,y:x,y:x,y"
        ),
    )
    parser.add_argument(
        "--inset",
        type=int,
        default=0,
        help="Crop this many pixels from each side after perspective correction.",
    )
    parser.add_argument(
        "--board-width-cm",
        type=float,
        default=28.0,
        help="Physical whiteboard width. Edge 1-2 and 4-3 are this length.",
    )
    parser.add_argument(
        "--board-height-cm",
        type=float,
        default=36.0,
        help="Physical whiteboard height. Edge 1-4 and 2-3 are this length.",
    )
    parser.add_argument(
        "--pixels-per-cm",
        type=float,
        default=20.0,
        help="Output scale for the perspective-corrected whiteboard.",
    )
    parser.add_argument(
        "--debug",
        type=Path,
        help="Optional path for an overlay showing the selected whiteboard region.",
    )
    parser.add_argument(
        "--circle-overlay",
        type=Path,
        help="Optional path for the corrected whiteboard with the detected circle overlaid in red.",
    )
    parser.add_argument(
        "--circle-mask",
        type=Path,
        help="Optional path for a binary mask of the detected circle stroke.",
    )
    parser.add_argument(
        "--circle-score",
        type=Path,
        help="Optional JSON path for hollow-circle score details.",
    )
    parser.add_argument(
        "--dark-threshold",
        type=int,
        default=90,
        help="Gray threshold for marker pixels; lower is stricter.",
    )
    parser.add_argument(
        "--min-area",
        type=int,
        default=300,
        help="Minimum dark component area to include in the circle mask.",
    )
    parser.add_argument(
        "--margin-x",
        type=int,
        default=40,
        help="Ignore this many corrected-board pixels on the left and right.",
    )
    parser.add_argument(
        "--margin-y",
        type=int,
        default=60,
        help="Ignore this many corrected-board pixels on the top and bottom.",
    )
    args = parser.parse_args()

    image = cv2.imread(str(args.input))
    if image is None:
        raise FileNotFoundError(f"Could not read image: {args.input}")

    corners = args.corners if args.corners is not None else detect_whiteboard_corners(image)
    corrected = crop_inset(
        warp_whiteboard(
            image,
            corners,
            board_width_cm=args.board_width_cm,
            board_height_cm=args.board_height_cm,
            pixels_per_cm=args.pixels_per_cm,
        ),
        args.inset,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.output), corrected):
        raise OSError(f"Could not write output image: {args.output}")

    if args.debug:
        args.debug.parent.mkdir(parents=True, exist_ok=True)
        write_debug_overlay(image, corners, args.debug)

    if args.circle_overlay or args.circle_mask or args.circle_score:
        mask = extract_marker_mask(
            corrected,
            dark_threshold=args.dark_threshold,
            margin_x=args.margin_x,
            margin_y=args.margin_y,
        )
        score = score_circle(mask, min_area=args.min_area)

        if args.circle_mask:
            args.circle_mask.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(args.circle_mask), mask):
                raise OSError(f"Could not write circle mask: {args.circle_mask}")

        if args.circle_overlay:
            args.circle_overlay.parent.mkdir(parents=True, exist_ok=True)
            overlay = draw_circle_score_overlay(corrected, mask, score)
            if not cv2.imwrite(str(args.circle_overlay), overlay):
                raise OSError(f"Could not write circle overlay: {args.circle_overlay}")

        if args.circle_score:
            args.circle_score.parent.mkdir(parents=True, exist_ok=True)
            args.circle_score.write_text(
                json.dumps(score, indent=2) + "\n",
                encoding="utf-8",
            )


if __name__ == "__main__":
    main()
