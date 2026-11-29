#!/usr/bin/env python3
"""Validate a robopolicy small-files dataset produced from FANUC recordings."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import h5py


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate robopolicy small-files layout.")
    parser.add_argument("dataset_root", type=Path)
    return parser.parse_args()


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def video_frame_count(path: Path) -> tuple[int, int, int]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"could not open video: {path}")
    try:
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return frames, width, height
    finally:
        cap.release()


def main() -> None:
    args = parse_args()
    root = args.dataset_root.resolve()
    dataset_manifest = load_json(root / "dataset_manifest.json")
    total_demos = 0
    total_samples = 0

    for task in dataset_manifest.get("tasks", []):
        task_slug = str(task["task_slug"])
        task_manifest = load_json(root / str(task["manifest"]))
        for shard in task_manifest.get("shards", []):
            h5_path = root / task_slug / str(shard["hdf5"])
            with h5py.File(h5_path, "r") as h5:
                for demo in shard.get("demos", []):
                    demo_key = str(demo["demo_key"])
                    g = h5[f"data/{demo_key}"]
                    length = int(demo["length"])
                    checks = {
                        "actions": g["actions"].shape[0],
                        "eef_pos": g["obs/robot0_eef_pos"].shape[0],
                        "eef_quat": g["obs/robot0_eef_quat"].shape[0],
                        "gripper": g["obs/robot0_gripper_qpos"].shape[0],
                        "timestamps": g["timestamps"].shape[0],
                    }
                    bad = {name: n for name, n in checks.items() if int(n) != length}
                    if bad:
                        raise RuntimeError(f"{demo_key}: length mismatch {bad}, expected {length}")
                    total_demos += 1
                    total_samples += length

            for cam, paths in shard.get("videos", {}).items():
                mp4_path = root / task_slug / str(paths["mp4"])
                sidecar_path = root / task_slug / str(paths["sidecar"])
                frames, width, height = video_frame_count(mp4_path)
                sidecar = load_json(sidecar_path)
                sidecar_frames = int(sidecar["frames"])
                segment_frames = sum(int(seg["frame_count"]) for seg in sidecar.get("segments", []))
                if frames != sidecar_frames or frames != segment_frames:
                    raise RuntimeError(
                        f"{cam}: video frames={frames}, sidecar={sidecar_frames}, segments={segment_frames}"
                    )
                print(f"{cam}: {frames} frames, {width}x{height}")

    print(f"OK: {total_demos} demos, {total_samples} aligned samples")


if __name__ == "__main__":
    main()
