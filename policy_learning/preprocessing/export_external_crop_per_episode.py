#!/usr/bin/env python
"""Export one selected/cropped external-camera MP4 per aligned episode."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import h5py
import numpy as np

from preprocessing.rebuild_external_crop_dataset import (
    _latest_indices,
    _read_frame_table,
    crop_resize,
)


def export(
    *,
    dataset_root: Path,
    task_slug: str,
    output_root: Path,
) -> None:
    dataset_root = dataset_root.resolve()
    output_root = output_root.resolve()
    if output_root.exists():
        raise FileExistsError(f"output already exists: {output_root}")

    task_root = dataset_root / task_slug
    hdf5_path = task_root / "shards/shard_000.hdf5"
    sidecar_path = task_root / "videos_shards/external/shard_000.json"
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
    crop_xywh = tuple(int(value) for value in sidecar["source_crop_xywh"])
    image_size = int(sidecar["width"])
    fps = float(sidecar["fps"])

    output_root.mkdir(parents=True)
    manifest_entries: list[dict[str, object]] = []
    total_frames = 0

    with h5py.File(hdf5_path, "r") as h5:
        demos = h5["data"]
        for segment in sidecar["segments"]:
            demo_key = str(segment["demo_key"])
            demo = demos[demo_key]
            source_episode = Path(str(demo.attrs["source_episode_dir"]))
            collection = source_episode.parent.name
            episode_id = source_episode.name
            episode_output = output_root / collection / episode_id
            episode_output.mkdir(parents=True)
            video_output = episode_output / "external_cropped.mp4"

            relative_seconds = np.asarray(
                demo["modalities/images/external/timestamps"], dtype=np.float64
            )
            start_ns = int(demo.attrs["trim_start_perf_ns"])
            query_ns = start_ns + np.rint(relative_seconds * 1e9).astype(np.int64)
            capture_ns, source_frames = _read_frame_table(
                source_episode / "external_frames.csv"
            )
            selected = source_frames[_latest_indices(capture_ns, query_ns)]
            expected = int(segment["frame_count"])
            if len(selected) != expected:
                raise ValueError(
                    f"{demo_key}: selected {len(selected)} frames, expected {expected}"
                )

            writer = cv2.VideoWriter(
                str(video_output),
                cv2.VideoWriter_fourcc(*"mp4v"),
                fps,
                (image_size, image_size),
            )
            if not writer.isOpened():
                raise RuntimeError(f"could not create {video_output}")
            capture = cv2.VideoCapture(str(source_episode / "external.mp4"))
            if not capture.isOpened():
                writer.release()
                raise RuntimeError(f"could not open {source_episode / 'external.mp4'}")
            current = -1
            try:
                for target in selected.tolist():
                    target = int(target)
                    if target <= current:
                        capture.set(cv2.CAP_PROP_POS_FRAMES, target)
                        current = target - 1
                    while current < target:
                        ok, frame = capture.read()
                        current += 1
                        if not ok:
                            raise RuntimeError(
                                f"failed to decode frame {target} from {source_episode}"
                            )
                    writer.write(crop_resize(frame, image_size, crop_xywh))
            finally:
                capture.release()
                writer.release()

            total_frames += expected
            manifest_entries.append(
                {
                    "demo_key": demo_key,
                    "collection": collection,
                    "episode_id": episode_id,
                    "frames": expected,
                    "fps": fps,
                    "video": str(video_output.relative_to(output_root)),
                    "source_episode": str(source_episode),
                }
            )

    if len(manifest_entries) != 150:
        raise ValueError(f"expected 150 episode videos, wrote {len(manifest_entries)}")
    if total_frames != int(sidecar["frames"]):
        raise ValueError(f"expected {sidecar['frames']} total frames, wrote {total_frames}")

    manifest = {
        "version": 1,
        "derived_training_dataset": str(dataset_root),
        "crop_xywh": list(crop_xywh),
        "output_image_size": image_size,
        "episode_count": len(manifest_entries),
        "total_frames": total_frames,
        "episodes": manifest_entries,
    }
    (output_root / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({key: manifest[key] for key in manifest if key != "episodes"}, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--task-slug", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    export(
        dataset_root=args.dataset_root,
        task_slug=str(args.task_slug),
        output_root=args.output_root,
    )


if __name__ == "__main__":
    main()
