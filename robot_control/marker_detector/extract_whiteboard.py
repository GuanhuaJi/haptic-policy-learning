#!/usr/bin/env python3
"""Extract this whiteboard scene with a perspective transform.

The board and lighting are assumed to be stable, but each image may have a
different perspective. The default mode detects the board corners from the
image, while --corners can override that detection.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path

import cv2
import numpy as np
from skimage.morphology import skeletonize


# Clockwise order: top-left, top-right, bottom-right, bottom-left.
DEFAULT_CORNERS = np.float32(
    [
        [139, 198],
        [832, 253],
        [824, 1002],
        [237, 1171],
    ]
)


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
    if aspect < 1.0 or aspect > 2.8:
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
        - abs(aspect - 1.42) * 8.0
    )


def detect_whiteboard_corners(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 40, 120)
    hough_lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180,
        threshold=70,
        minLineLength=170,
        maxLineGap=55,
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
        if length <= 180:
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
    top = sorted(
        [
            candidate
            for candidate in horizontal
            if (candidate["segment"][1] + candidate["segment"][3]) / 2 < 450
        ],
        key=lambda candidate: -float(candidate["length"]),
    )[:12]
    bottom = sorted(
        [
            candidate
            for candidate in horizontal
            if (candidate["segment"][1] + candidate["segment"][3]) / 2 > 800
        ],
        key=lambda candidate: -float(candidate["length"]),
    )[:12]
    left = sorted(
        [
            candidate
            for candidate in vertical
            if (candidate["segment"][0] + candidate["segment"][2]) / 2 < 350
        ],
        key=lambda candidate: -float(candidate["length"]),
    )[:12]
    right = sorted(
        [
            candidate
            for candidate in vertical
            if (candidate["segment"][0] + candidate["segment"][2]) / 2 > 550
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


def warp_whiteboard(image: np.ndarray, corners: np.ndarray) -> np.ndarray:
    tl, tr, br, bl = corners
    width = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
    height = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))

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


def extract_line_masks(image: np.ndarray) -> list[dict[str, object]]:
    """Extract the three fixed dark marker strokes from the corrected board."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape

    raw_mask = cv2.inRange(gray, 0, 90)

    # Ignore the whiteboard frame and tiny border shadows. These margins are
    # calibrated for this fixed setup after perspective correction.
    roi = np.zeros_like(raw_mask)
    roi[60 : height - 80, 40 : width - 40] = 255
    raw_mask = cv2.bitwise_and(raw_mask, roi)
    raw_mask = cv2.morphologyEx(
        raw_mask,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (3, 2)),
        iterations=1,
    )

    # This grouped mask bridges short horizontal gaps so the broken middle
    # stroke is counted as one line.
    grouped_mask = cv2.morphologyEx(
        raw_mask,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (45, 7)),
        iterations=1,
    )
    grouped_mask = cv2.morphologyEx(
        grouped_mask,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3)),
        iterations=1,
    )

    count, labels, stats, _ = cv2.connectedComponentsWithStats(grouped_mask, 8)
    lines: list[dict[str, object]] = []

    for label in range(1, count):
        x, y, box_width, box_height, area = stats[label]
        if area < 500 or box_width < 180:
            continue

        component = ((labels == label).astype(np.uint8)) * 255
        nearby_component = cv2.dilate(
            component,
            cv2.getStructuringElement(cv2.MORPH_RECT, (5, 9)),
            iterations=1,
        )

        # Overlay the real dark pixels near each grouped component, not the
        # whole bridged component, so visual gaps stay natural.
        stroke = cv2.bitwise_and(raw_mask, nearby_component)
        stroke = cv2.dilate(
            stroke,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
            iterations=1,
        )

        raw_near_component = cv2.bitwise_and(raw_mask, nearby_component)
        raw_count, _, raw_stats, _ = cv2.connectedComponentsWithStats(
            raw_near_component, 8
        )
        raw_part_boxes = []
        for raw_label in range(1, raw_count):
            raw_x, raw_y, raw_width, raw_height, raw_area = raw_stats[raw_label]
            if raw_area >= 25:
                raw_part_boxes.append(
                    (
                        int(raw_x),
                        int(raw_y),
                        int(raw_width),
                        int(raw_height),
                        int(raw_area),
                    )
                )
        raw_part_boxes.sort(key=lambda box: box[0])

        lines.append(
            {
                "box": (int(x), int(y), int(box_width), int(box_height)),
                "mask": stroke,
                "raw_parts": len(raw_part_boxes),
                "raw_part_boxes": raw_part_boxes,
                "is_broken": len(raw_part_boxes) > 1,
            }
        )

    lines.sort(key=lambda line: line["box"][1])  # type: ignore[index]
    return lines


def combine_line_masks(lines: list[dict[str, object]], shape: tuple[int, int]) -> np.ndarray:
    line_mask = np.zeros(shape, dtype=np.uint8)
    for line in lines:
        line_mask = cv2.bitwise_or(line_mask, line["mask"])  # type: ignore[arg-type]
    return line_mask


def score_line_width(mask: np.ndarray) -> dict[str, float | int]:
    binary = mask > 0
    skeleton = skeletonize(binary)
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

    # 100 is very consistent. A coefficient of variation of 0.45 or higher is
    # treated as poor for this fixed marker setup.
    score = 100.0 * max(0.0, 1.0 - coefficient / 0.45)
    return {
        "score": round(score, 2),
        "mean_width_px": round(mean_width, 2),
        "std_width_px": round(std_width, 2),
        "coefficient_of_variation": round(float(coefficient), 4),
        "sample_count": int(widths.size),
    }


def score_line_continuity(
    raw_part_boxes: list[tuple[int, int, int, int, int]],
) -> dict[str, object]:
    if not raw_part_boxes:
        return {
            "gap_count": 0,
            "gap_widths_px": [],
            "total_gap_width_px": 0,
            "continuity_score": 0.0,
        }

    gap_widths = []
    for left, right in zip(raw_part_boxes, raw_part_boxes[1:]):
        left_end = left[0] + left[2]
        right_start = right[0]
        gap_widths.append(max(0, right_start - left_end))

    first_x = raw_part_boxes[0][0]
    last_x = raw_part_boxes[-1][0] + raw_part_boxes[-1][2]
    total_span = max(1, last_x - first_x)
    total_gap = sum(gap_widths)
    continuity_score = 100.0 * max(0.0, 1.0 - total_gap / total_span)

    return {
        "gap_count": len(gap_widths),
        "gap_widths_px": gap_widths,
        "total_gap_width_px": int(total_gap),
        "continuity_score": round(continuity_score, 2),
    }


def score_all_lines(lines: list[dict[str, object]]) -> list[dict[str, object]]:
    scores = []
    for index, line in enumerate(lines, start=1):
        width_score = score_line_width(line["mask"])  # type: ignore[arg-type]
        continuity = score_line_continuity(line["raw_part_boxes"])  # type: ignore[arg-type]
        combined_score = (
            0.65 * float(width_score["score"])
            + 0.35 * float(continuity["continuity_score"])
        )
        scores.append(
            {
                "line_index_top_to_bottom": index,
                "box": line["box"],
                "raw_parts": line["raw_parts"],
                "is_broken": line["is_broken"],
                **continuity,
                "width_consistency": width_score,
                "combined_score": round(combined_score, 2),
            }
        )
    return scores


def score_unbroken_lines(lines: list[dict[str, object]]) -> list[dict[str, object]]:
    scores = []
    for index, line in enumerate(lines, start=1):
        if line["is_broken"]:
            continue
        score = score_line_width(line["mask"])  # type: ignore[arg-type]
        scores.append(
            {
                "line_index_top_to_bottom": index,
                "box": line["box"],
                "raw_parts": line["raw_parts"],
                **score,
            }
        )
    return scores


def overlay_mask_red(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    overlay = image.copy()
    red = np.zeros_like(overlay)
    red[:, :, 2] = 255
    selected = mask > 0
    overlay[selected] = (overlay[selected] * 0.15 + red[selected] * 0.85).astype(np.uint8)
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
        description="Perspective-correct the whiteboard image."
    )
    parser.add_argument("input", type=Path, help="Input image path")
    parser.add_argument("output", type=Path, help="Output image path")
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
        "--debug",
        type=Path,
        help="Optional path for an overlay showing the selected whiteboard region.",
    )
    parser.add_argument(
        "--line-overlay",
        type=Path,
        help="Optional path for the corrected whiteboard with the three marker lines overlaid in red.",
    )
    parser.add_argument(
        "--line-mask",
        type=Path,
        help="Optional path for a binary mask of the detected three marker lines.",
    )
    parser.add_argument(
        "--line-scores",
        type=Path,
        help="Optional JSON path for width-consistency scores of the unbroken marker lines.",
    )
    parser.add_argument(
        "--expected-lines",
        type=int,
        help="Optional expected number of line groups; prints a warning if the detected count differs.",
    )
    args = parser.parse_args()

    image = cv2.imread(str(args.input))
    if image is None:
        raise FileNotFoundError(f"Could not read image: {args.input}")

    corners = args.corners if args.corners is not None else detect_whiteboard_corners(image)

    corrected = warp_whiteboard(image, corners)
    corrected = crop_inset(corrected, args.inset)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.output), corrected):
        raise OSError(f"Could not write output image: {args.output}")

    if args.debug:
        args.debug.parent.mkdir(parents=True, exist_ok=True)
        write_debug_overlay(image, corners, args.debug)

    if args.line_overlay or args.line_mask or args.line_scores:
        lines = extract_line_masks(corrected)
        if args.expected_lines is not None and len(lines) != args.expected_lines:
            print(
                f"warning: expected {args.expected_lines} line groups, found {len(lines)}"
            )
        line_mask = combine_line_masks(lines, corrected.shape[:2])

        if args.line_mask:
            args.line_mask.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(args.line_mask), line_mask):
                raise OSError(f"Could not write line mask: {args.line_mask}")

        if args.line_overlay:
            line_overlay = overlay_mask_red(corrected, line_mask)
            args.line_overlay.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(args.line_overlay), line_overlay):
                raise OSError(f"Could not write line overlay: {args.line_overlay}")

        if args.line_scores:
            scores = score_unbroken_lines(lines)
            args.line_scores.parent.mkdir(parents=True, exist_ok=True)
            args.line_scores.write_text(
                json.dumps(
                    {
                        "method": "skeletonize + distanceTransform stroke width coefficient of variation",
                        "score_meaning": "higher is better; width score measures stroke thickness consistency, continuity score penalizes gaps",
                        "all_line_scores": score_all_lines(lines),
                        "scores": scores,
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )


if __name__ == "__main__":
    main()
