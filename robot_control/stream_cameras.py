#!/usr/bin/env python3
"""Live-stream both RealSense cameras at 640x480 @ 30 fps, side by side.

Each camera runs in its own thread doing a blocking wait_for_frames (the robust
RealSense pattern); the main thread just composites the latest frames and shows
them with an FPS + status overlay. No robot / recording / batch logic.

    python stream_cameras.py                       # all cameras
    python stream_cameras.py --serial 349422070607 # only this one
    q / Esc to quit.
"""
from __future__ import annotations

import argparse
import threading
import time

import cv2
import numpy as np
import pyrealsense2 as rs

WIDTH, HEIGHT, FPS = 640, 480, 30
STALL_S = 1.0  # mark a panel STALLED if no frame for this long


class CameraStream:
    def __init__(self, serial: str, label: str) -> None:
        self.serial = serial
        self.label = label
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._last_frame_perf = 0.0
        self._fps = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name=label, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=3.0)

    def _run(self) -> None:
        pipeline = rs.pipeline()
        cfg = rs.config()
        cfg.enable_device(self.serial)
        cfg.enable_stream(rs.stream.color, WIDTH, HEIGHT, rs.format.bgr8, FPS)
        pipeline.start(cfg)
        print(f"[{self.label}] streaming serial={self.serial}")
        window_start = time.perf_counter()
        window_frames = 0
        try:
            while not self._stop.is_set():
                ok, frames = pipeline.try_wait_for_frames(2000)
                if not ok:
                    continue
                color = frames.get_color_frame()
                if not color:
                    continue
                img = np.array(color.get_data(), copy=True)
                now = time.perf_counter()
                window_frames += 1
                if now - window_start >= 0.5:
                    fps = window_frames / (now - window_start)
                    window_start = now
                    window_frames = 0
                else:
                    fps = None
                with self._lock:
                    self._frame = img
                    self._last_frame_perf = now
                    if fps is not None:
                        self._fps = fps
        finally:
            try:
                pipeline.stop()
            except RuntimeError:
                pass
            print(f"[{self.label}] stopped")

    def panel(self) -> np.ndarray:
        with self._lock:
            frame = None if self._frame is None else self._frame.copy()
            fps = self._fps
            age = time.perf_counter() - self._last_frame_perf if self._last_frame_perf else 1e9
        if frame is None:
            frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        stalled = age > STALL_S
        header = f"{self.label}  {fps:4.1f} fps"
        color = (0, 0, 255) if stalled else (0, 220, 0)
        if stalled:
            header += f"  STALLED {age:.1f}s"
        cv2.rectangle(frame, (0, 0), (WIDTH, 26), (0, 0, 0), -1)
        cv2.putText(frame, header, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
        return frame


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--serial", action="append", default=None, help="stream only this serial (repeatable)")
    args = p.parse_args()

    devices = list(rs.context().query_devices())
    if not devices:
        raise SystemExit("No RealSense devices found. (check USB / kernel / ./reset-cameras.sh)")

    streams: list[CameraStream] = []
    for d in devices:
        serial = d.get_info(rs.camera_info.serial_number)
        name = d.get_info(rs.camera_info.name)
        if args.serial and serial not in args.serial:
            continue
        label = name.split()[-1] if name else serial  # D435 / D405
        streams.append(CameraStream(serial, f"{label}"))
    if not streams:
        raise SystemExit(f"No cameras matched --serial {args.serial}")

    for s in streams:
        s.start()

    win = "RealSense stream (q/Esc to quit)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    try:
        while True:
            combined = np.hstack([s.panel() for s in streams])
            cv2.imshow(win, combined)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    finally:
        for s in streams:
            s.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
