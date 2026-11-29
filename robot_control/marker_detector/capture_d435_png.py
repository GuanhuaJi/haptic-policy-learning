#!/usr/bin/env python3
"""Capture one D435 color frame as PNG."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pyrealsense2 as rs


def find_d435(serial_override: str | None) -> tuple[str, str]:
    devices = []
    for device in rs.context().query_devices():
        name = device.get_info(rs.camera_info.name)
        serial = device.get_info(rs.camera_info.serial_number)
        devices.append((name, serial))
        if serial_override and serial == serial_override:
            return name, serial
    if serial_override:
        raise RuntimeError(f"Could not find RealSense serial {serial_override}")
    for name, serial in devices:
        if "D435" in name:
            return name, serial
    available = ", ".join(f"{name} serial={serial}" for name, serial in devices) or "none"
    raise RuntimeError(f"Could not find D435. Available devices: {available}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--serial")
    parser.add_argument("--warmup", type=int, default=60)
    args = parser.parse_args()

    name, serial = find_d435(args.serial)
    print(f"[capture] using {name} serial={serial}")

    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_device(serial)
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    pipeline.start(config)
    try:
        image = None
        for _ in range(max(1, args.warmup)):
            frames = pipeline.wait_for_frames(1000)
            color = frames.get_color_frame()
            if color:
                image = np.asanyarray(color.get_data()).copy()
        if image is None:
            raise RuntimeError("No D435 color frame received")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(args.output), image):
            raise RuntimeError(f"Failed to write {args.output}")
        print(f"[capture] saved {args.output} shape={image.shape}")
    finally:
        pipeline.stop()


if __name__ == "__main__":
    main()
