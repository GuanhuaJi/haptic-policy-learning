#!/usr/bin/env python3
"""Propose hex-key insertion-to-rotation boundaries for unannotated episodes."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from server import ANNOTATION_DIR, DEFAULT_BATCHES, AnnotationApp


DEPTH_DROP_M = 0.040
HOLD_SECONDS = 4.0
MIN_AVAILABLE_HOLD_SECONDS = 2.0
MIN_DEPTH_HOLD_FRACTION = 0.80
YAW_LOOKAHEAD_SECONDS = 8.0
MIN_YAW_GAIN_DEG = 10.0


def load_column(rows: list[dict[str, str]], name: str, dtype: type = float) -> np.ndarray:
    return np.asarray([dtype(row[name]) for row in rows])


def detect_boundary(csv_path: Path) -> tuple[int, float, dict]:
    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"empty CSV: {csv_path}")

    time_ns = load_column(rows, "t_perf_ns", int).astype(np.int64)
    time_sec = (time_ns - time_ns[0]).astype(np.float64) / 1_000_000_000
    z = load_column(rows, "curr_z_m")
    yaw = load_column(rows, "target_yaw_deg")
    count = len(rows)
    baseline_z = float(np.median(z[: min(100, count)]))
    depth_threshold = baseline_z - DEPTH_DROP_M
    below = z <= depth_threshold
    crossings = np.flatnonzero(below & ~np.r_[False, below[:-1]])

    evaluated = []
    selected = None
    for crossing_value in crossings:
        crossing = int(crossing_value)
        hold_end = int(np.searchsorted(time_sec, time_sec[crossing] + HOLD_SECONDS, side="right"))
        available_hold = float(time_sec[min(count - 1, hold_end - 1)] - time_sec[crossing])
        if available_hold < MIN_AVAILABLE_HOLD_SECONDS:
            continue
        yaw_end = int(np.searchsorted(time_sec, time_sec[crossing] + YAW_LOOKAHEAD_SECONDS, side="right"))
        hold_fraction = float(np.mean(below[crossing:hold_end]))
        yaw_gain = float(np.max(yaw[crossing:yaw_end]) - yaw[crossing])
        candidate = {
            "position": crossing,
            "time_sec": float(time_sec[crossing]),
            "hold_fraction": hold_fraction,
            "yaw_gain_deg": yaw_gain,
        }
        evaluated.append(candidate)
        if hold_fraction >= MIN_DEPTH_HOLD_FRACTION and yaw_gain >= MIN_YAW_GAIN_DEG:
            selected = candidate
            break

    if selected is None:
        confidence = 0.70
        split = count
        reason = "no sustained insertion followed by rotation was detected"
    else:
        hold_score = np.clip(
            (selected["hold_fraction"] - MIN_DEPTH_HOLD_FRACTION)
            / (1.0 - MIN_DEPTH_HOLD_FRACTION),
            0.0,
            1.0,
        )
        yaw_score = np.clip((selected["yaw_gain_deg"] - MIN_YAW_GAIN_DEG) / 30.0, 0.0, 1.0)
        confidence = float(0.72 + 0.18 * hold_score + 0.09 * yaw_score)
        split = int(selected["position"])
        reason = "sustained 40 mm insertion depth followed by continued yaw rotation"

    details = {
        "detector_version": "auto_hexkey_v1",
        "reason": reason,
        "baseline_z_m": baseline_z,
        "depth_threshold_m": depth_threshold,
        "depth_drop_m": DEPTH_DROP_M,
        "hold_seconds": HOLD_SECONDS,
        "minimum_hold_fraction": MIN_DEPTH_HOLD_FRACTION,
        "yaw_lookahead_seconds": YAW_LOOKAHEAD_SECONDS,
        "minimum_yaw_gain_deg": MIN_YAW_GAIN_DEG,
        "crossing_count": int(len(crossings)),
        "evaluated_candidates": evaluated,
        "selected_candidate": selected,
    }
    return split, confidence, details


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", action="append", type=Path, dest="batches")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite-auto", action="store_true")
    args = parser.parse_args()

    app = AnnotationApp(args.batches or DEFAULT_BATCHES)
    pending = []
    skipped = []
    for batch_id, batch_path in app.batches.items():
        for episode in app.metadata[batch_id].get("episodes", []):
            episode_id = episode.get("episode_id", "")
            annotation_path = app.annotation_path(batch_id, episode_id)
            if annotation_path.is_file():
                existing = json.loads(annotation_path.read_text(encoding="utf-8"))
                if not (args.overwrite_auto and existing.get("annotation_source") == "auto_hexkey_v1"):
                    skipped.append((batch_id, episode_id))
                    continue
            split, confidence, details = detect_boundary(batch_path / episode_id / "robot_control.csv")
            pending.append(
                {
                    "batch_id": batch_id,
                    "episode_id": episode_id,
                    "split_row_index": split,
                    "annotation_source": "auto_hexkey_v1",
                    "confidence": confidence,
                    "detector_details": details,
                    "note": "",
                }
            )

    print(f"manual/existing annotations preserved: {len(skipped)}")
    print(f"automatic proposals: {len(pending)}")
    transitions = sum(item["detector_details"]["selected_candidate"] is not None for item in pending)
    print(f"transition detected: {transitions}; all-insertion proposed: {len(pending) - transitions}")
    if args.dry_run:
        for item in pending[:20]:
            selected = item["detector_details"]["selected_candidate"]
            print(item["batch_id"], item["episode_id"], item["split_row_index"], item["confidence"], bool(selected))
        return

    for index, item in enumerate(pending, 1):
        app.save_annotation(item, update_manifest=False)
        if index % 25 == 0 or index == len(pending):
            print(f"saved {index}/{len(pending)}", flush=True)
    app.write_model_manifest()
    print(f"manifest: {len(pending) + len(skipped)} annotated episodes")


if __name__ == "__main__":
    main()
