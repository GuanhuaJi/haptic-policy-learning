#!/usr/bin/env python
"""Clone a converted dataset while rebuilding only its external-camera video.

All HDF5 modalities, including force windows, remain byte-for-byte identical.
External frames are re-selected from the original episode videos using the
timestamps stored in the converted shard, cropped in source space, and encoded
back into the cloned dataset.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path
from typing import Any

import cv2
import h5py
import numpy as np


def crop_resize(
    frame_bgr: np.ndarray,
    image_size: int,
    crop_xywh: tuple[int, int, int, int],
) -> np.ndarray:
    height, width = frame_bgr.shape[:2]
    x0, y0, crop_w, crop_h = (int(value) for value in crop_xywh)
    if crop_w <= 0 or crop_h <= 0 or crop_w != crop_h:
        raise ValueError(f"crop_xywh must define a positive square crop, got {crop_xywh}")
    if x0 < 0 or y0 < 0 or x0 + crop_w > width or y0 + crop_h > height:
        raise ValueError(
            f"crop_xywh={crop_xywh} is outside source frame width={width}, height={height}"
        )
    cropped = frame_bgr[y0 : y0 + crop_h, x0 : x0 + crop_w]
    return cv2.resize(
        cropped,
        (int(image_size), int(image_size)),
        interpolation=cv2.INTER_AREA,
    )


def _read_frame_table(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    capture_ns = np.asarray(
        [int(float(row["t_capture_perf_ns"])) for row in rows], dtype=np.int64
    )
    frame_index = np.asarray(
        [int(float(row["frame_index"])) for row in rows], dtype=np.int64
    )
    return capture_ns, frame_index


def _latest_indices(source_ns: np.ndarray, query_ns: np.ndarray) -> np.ndarray:
    indices = np.searchsorted(source_ns, query_ns, side="right") - 1
    return np.clip(indices, 0, len(source_ns) - 1).astype(np.int64)


def _write_selected_frames(
    writer: cv2.VideoWriter,
    *,
    source_video: Path,
    selected_indices: np.ndarray,
    image_size: int,
    crop_xywh: tuple[int, int, int, int],
) -> None:
    capture = cv2.VideoCapture(str(source_video))
    if not capture.isOpened():
        raise RuntimeError(f"could not open source video: {source_video}")
    current = -1
    try:
        for target in selected_indices.tolist():
            target = int(target)
            if target <= current:
                capture.set(cv2.CAP_PROP_POS_FRAMES, target)
                current = target - 1
            while current < target:
                ok, frame = capture.read()
                current += 1
                if not ok:
                    raise RuntimeError(
                        f"failed to decode frame {target} from {source_video}"
                    )
            writer.write(crop_resize(frame, image_size, crop_xywh))
    finally:
        capture.release()


def _replace_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def rebuild(
    *,
    source_root: Path,
    output_root: Path,
    task_slug: str,
    crop_xywh: tuple[int, int, int, int],
    image_size: int,
) -> None:
    source_root = source_root.resolve()
    output_root = output_root.resolve()
    if output_root.exists():
        raise FileExistsError(f"output already exists: {output_root}")

    shutil.copytree(source_root, output_root)
    task_root = output_root / task_slug
    hdf5_path = task_root / "shards" / "shard_000.hdf5"
    external_dir = task_root / "videos_shards" / "external"
    external_video = external_dir / "shard_000.mp4"
    external_sidecar_path = external_dir / "shard_000.json"
    external_sidecar = json.loads(external_sidecar_path.read_text(encoding="utf-8"))
    fps = float(external_sidecar["fps"])

    temporary_video = external_dir / "shard_000.cropped.tmp.mp4"
    writer = cv2.VideoWriter(
        str(temporary_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (int(image_size), int(image_size)),
    )
    if not writer.isOpened():
        raise RuntimeError(f"could not open output video: {temporary_video}")

    frames_written = 0
    try:
        with h5py.File(hdf5_path, "r") as h5:
            demos = h5["data"]
            for segment in external_sidecar["segments"]:
                demo_key = str(segment["demo_key"])
                demo = demos[demo_key]
                source_episode = Path(str(demo.attrs["source_episode_dir"]))
                relative_seconds = np.asarray(
                    demo["modalities/images/external/timestamps"], dtype=np.float64
                )
                start_ns = int(demo.attrs["trim_start_perf_ns"])
                query_ns = start_ns + np.rint(relative_seconds * 1e9).astype(np.int64)
                capture_ns, source_frame = _read_frame_table(
                    source_episode / "external_frames.csv"
                )
                selected = source_frame[_latest_indices(capture_ns, query_ns)]
                expected = int(segment["frame_count"])
                if len(selected) != expected:
                    raise ValueError(
                        f"{demo_key}: selected {len(selected)} frames, expected {expected}"
                    )
                _write_selected_frames(
                    writer,
                    source_video=source_episode / "external.mp4",
                    selected_indices=selected,
                    image_size=image_size,
                    crop_xywh=crop_xywh,
                )
                frames_written += len(selected)
    finally:
        writer.release()

    if frames_written != int(external_sidecar["frames"]):
        raise ValueError(
            f"wrote {frames_written} external frames, expected {external_sidecar['frames']}"
        )
    temporary_video.replace(external_video)

    external_sidecar["height"] = int(image_size)
    external_sidecar["width"] = int(image_size)
    external_sidecar["source_crop_xywh"] = list(crop_xywh)
    external_sidecar["derived_from"] = str(source_root)
    _replace_json(external_sidecar_path, external_sidecar)

    report_path = output_root / "conversion_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["output_root"] = str(output_root)
    report["external_crop_xywh"] = list(crop_xywh)
    report["derived_from"] = str(source_root)
    _replace_json(report_path, report)

    manifest_path = output_root / "dataset_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["external_crop_xywh"] = list(crop_xywh)
    manifest["derived_from"] = str(source_root)
    _replace_json(manifest_path, manifest)

    with h5py.File(hdf5_path, "r") as h5:
        first_demo = h5["data"][sorted(h5["data"].keys())[0]]
        if "force_window" not in first_demo["obs"]:
            raise ValueError("derived dataset unexpectedly lost obs/force_window")

    print(
        json.dumps(
            {
                "source_root": str(source_root),
                "output_root": str(output_root),
                "task_slug": task_slug,
                "external_crop_xywh": list(crop_xywh),
                "frames_written": frames_written,
                "force_preserved": True,
            },
            indent=2,
        )
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--task-slug", required=True)
    parser.add_argument("--crop-xywh", type=int, nargs=4, required=True)
    parser.add_argument("--image-size", type=int, default=256)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rebuild(
        source_root=args.source_root,
        output_root=args.output_root,
        task_slug=str(args.task_slug),
        crop_xywh=tuple(int(value) for value in args.crop_xywh),
        image_size=int(args.image_size),
    )


if __name__ == "__main__":
    main()
