#!/usr/bin/env python3
"""Extract a whiteboard image and score one hollow marker square.

This is the square-only companion to extract_whiteboard.py. It keeps the same
whiteboard corner detection and perspective correction flow, but replaces the
horizontal-line grouping/scoring with a single hollow-square analysis.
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


def empty_runs(occupied: np.ndarray) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for index, value in enumerate(occupied):
        if not value and start is None:
            start = index
        elif value and start is not None:
            runs.append((start, index - start))
            start = None
    if start is not None:
        runs.append((start, occupied.size - start))
    return runs


def longest_empty_run(occupied: np.ndarray) -> int:
    runs = empty_runs(occupied)
    return max((length for _, length in runs), default=0)


def score_side_coverage(
    values: np.ndarray,
    side_length: float,
    bin_count: int,
    min_gap_px: float,
) -> dict[str, float | int]:
    if side_length <= 0 or values.size == 0:
        return {
            "coverage": 0.0,
            "max_gap_px": float(side_length),
            "gap_count": int(bin_count),
            "sample_count": int(values.size),
        }

    clipped = np.clip(values, 0.0, max(side_length - 1e-6, 1e-6))
    bins = np.floor(clipped / side_length * bin_count).astype(np.int32)
    bins = np.clip(bins, 0, bin_count - 1)
    occupied = np.zeros(bin_count, dtype=bool)
    occupied[bins] = True
    bin_px = side_length / bin_count
    min_gap_bins = max(1, int(math.ceil(min_gap_px / max(bin_px, 1e-6))))
    runs = empty_runs(occupied)
    significant_gaps = [length for _, length in runs if length >= min_gap_bins]
    max_gap_px = longest_empty_run(occupied) * bin_px
    return {
        "coverage": round(float(occupied.mean()), 4),
        "max_gap_px": round(float(max_gap_px), 2),
        "gap_count": int(len(significant_gaps)),
        "sample_count": int(values.size),
    }


def score_square(mask: np.ndarray, min_area: int) -> dict[str, object]:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if count <= 1:
        raise RuntimeError("Could not find dark square pixels")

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
        raise RuntimeError(f"Could not find a square component with area >= {min_area}")

    binary = kept > 0
    skeleton = skeletonize_binary(binary)
    ys, xs = np.nonzero(skeleton)
    if xs.size < 20:
        raise RuntimeError("Not enough skeleton pixels to score a square")

    x, y, width, height = cv2.boundingRect(kept)
    x0 = float(x)
    y0 = float(y)
    x1 = float(x + width - 1)
    y1 = float(y + height - 1)
    side_w = max(1.0, x1 - x0)
    side_h = max(1.0, y1 - y0)

    points = np.column_stack([xs.astype(np.float32), ys.astype(np.float32)])
    distances = np.column_stack(
        [
            np.abs(points[:, 1] - y0),  # top
            np.abs(points[:, 0] - x1),  # right
            np.abs(points[:, 1] - y1),  # bottom
            np.abs(points[:, 0] - x0),  # left
        ]
    )
    nearest_side = np.argmin(distances, axis=1)
    nearest_distance = distances[np.arange(points.shape[0]), nearest_side]
    side_band_px = max(8.0, min(side_w, side_h) * 0.16)
    valid_side_points = nearest_distance <= side_band_px

    side_names = ["top", "right", "bottom", "left"]
    side_lengths = [side_w, side_h, side_w, side_h]
    bin_count = 80
    min_gap_px = max(8.0, min(side_w, side_h) * 0.04)
    sides: dict[str, dict[str, float | int]] = {}
    straightness_scores = []
    coverage_scores = []
    gap_counts = []
    max_gaps = []

    for side_index, side_name in enumerate(side_names):
        side_mask = valid_side_points & (nearest_side == side_index)
        side_points = points[side_mask]
        side_distances = nearest_distance[side_mask]
        if side_index in (0, 2):
            projection = side_points[:, 0] - x0 if side_points.size else np.array([])
        else:
            projection = side_points[:, 1] - y0 if side_points.size else np.array([])

        coverage = score_side_coverage(
            projection,
            side_lengths[side_index],
            bin_count=bin_count,
            min_gap_px=min_gap_px,
        )
        mean_distance = float(np.mean(side_distances)) if side_distances.size else side_band_px
        straightness = 100.0 * max(0.0, 1.0 - mean_distance / side_band_px)
        sides[side_name] = {
            **coverage,
            "mean_edge_distance_px": round(mean_distance, 2),
            "straightness_score": round(straightness, 2),
        }
        straightness_scores.append(straightness)
        coverage_scores.append(float(coverage["coverage"]) * 100.0)
        gap_counts.append(int(coverage["gap_count"]))
        max_gaps.append(float(coverage["max_gap_px"]))

    side_coverage_score = float(np.mean(coverage_scores))
    straightness_score = float(np.mean(straightness_scores))
    total_gap_count = int(sum(gap_counts))
    max_gap_px = float(max(max_gaps, default=0.0))
    max_gap_fraction = max_gap_px / max(side_w, side_h, 1.0)
    gap_penalty = min(45.0, total_gap_count * 7.5 + max_gap_fraction * 50.0)
    closure_score = max(0.0, side_coverage_score - gap_penalty)

    aspect = side_w / max(side_h, 1.0)
    aspect_error = abs(math.log(max(aspect, 1e-6)))
    aspect_score = 100.0 * max(0.0, 1.0 - aspect_error / math.log(1.45))

    contours, _ = cv2.findContours(kept, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour_area = float(sum(cv2.contourArea(contour) for contour in contours))
    rect_area = float(width * height)
    fill_ratio = contour_area / rect_area if rect_area else 0.0

    width_score = score_stroke_width(kept)
    combined_score = (
        0.35 * closure_score
        + 0.25 * straightness_score
        + 0.20 * aspect_score
        + 0.20 * float(width_score["score"])
    )

    return {
        "method": "square side coverage + gap count + edge straightness + stroke width consistency",
        "score_meaning": "higher is better; gaps count missing side segments in the hollow square",
        "square": {
            "box": [int(x), int(y), int(width), int(height)],
            "center_px": [round(float(x0 + side_w / 2.0), 2), round(float(y0 + side_h / 2.0), 2)],
            "width_px": round(float(side_w), 2),
            "height_px": round(float(side_h), 2),
            "aspect_ratio": round(float(aspect), 4),
            "aspect_score": round(float(aspect_score), 2),
            "side_coverage_score": round(float(side_coverage_score), 2),
            "edge_straightness_score": round(float(straightness_score), 2),
            "gap_count": total_gap_count,
            "max_gap_px": round(max_gap_px, 2),
            "closure_score": round(float(closure_score), 2),
            "fill_ratio": round(float(fill_ratio), 4),
            "stroke_width_consistency": width_score,
            "combined_score": round(float(combined_score), 2),
            "sides": sides,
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


def draw_square_score_overlay(image: np.ndarray, mask: np.ndarray, score: dict[str, object]) -> np.ndarray:
    overlay = overlay_mask_red(image, mask)
    square = score["square"]  # type: ignore[index]
    x, y, width, height = square["box"]  # type: ignore[index]
    cv2.rectangle(overlay, (int(x), int(y)), (int(x + width), int(y + height)), (0, 255, 0), 2)
    center = square["center_px"]  # type: ignore[index]
    cv2.circle(overlay, (int(round(center[0])), int(round(center[1]))), 4, (255, 0, 0), -1)  # type: ignore[index]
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
        description="Perspective-correct a whiteboard image and score one hollow marker square."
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
        "--square-overlay",
        type=Path,
        help="Optional path for the corrected whiteboard with the detected square overlaid in red.",
    )
    parser.add_argument(
        "--square-mask",
        type=Path,
        help="Optional path for a binary mask of the detected square stroke.",
    )
    parser.add_argument(
        "--square-score",
        type=Path,
        help="Optional JSON path for hollow-square score details.",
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
        help="Minimum dark component area to include in the square mask.",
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

    if args.square_overlay or args.square_mask or args.square_score:
        mask = extract_marker_mask(
            corrected,
            dark_threshold=args.dark_threshold,
            margin_x=args.margin_x,
            margin_y=args.margin_y,
        )
        score = score_square(mask, min_area=args.min_area)

        if args.square_mask:
            args.square_mask.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(args.square_mask), mask):
                raise OSError(f"Could not write square mask: {args.square_mask}")

        if args.square_overlay:
            args.square_overlay.parent.mkdir(parents=True, exist_ok=True)
            overlay = draw_square_score_overlay(corrected, mask, score)
            if not cv2.imwrite(str(args.square_overlay), overlay):
                raise OSError(f"Could not write square overlay: {args.square_overlay}")

        if args.square_score:
            args.square_score.parent.mkdir(parents=True, exist_ok=True)
            args.square_score.write_text(
                json.dumps(score, indent=2) + "\n",
                encoding="utf-8",
            )


if __name__ == "__main__":
    main()
