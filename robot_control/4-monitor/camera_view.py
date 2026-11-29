#!/usr/bin/env python3
"""Real-time USB camera viewer.

Threaded V4L2 capture + MJPEG decode for high FPS on UVC webcams.
Keys: q / ESC = quit, s = save snapshot, f = toggle fullscreen.
"""
from __future__ import annotations

import argparse
import threading
import time
from pathlib import Path

import cv2
import numpy as np


class CameraGrabber:
    """Background thread that always holds the most recent frame."""

    def __init__(self, device: int, width: int, height: int, fps: int, fourcc: str) -> None:
        cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
        if not cap.isOpened():
            raise RuntimeError(f"failed to open /dev/video{device}")

        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS, fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self.cap = cap
        self.lock = threading.Lock()
        self.frame: np.ndarray | None = None
        self.frame_id = 0
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self) -> None:
        while self.running:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.001)
                continue
            with self.lock:
                self.frame = frame
                self.frame_id += 1

    def read(self) -> tuple[int, np.ndarray | None]:
        with self.lock:
            return self.frame_id, None if self.frame is None else self.frame

    def stop(self) -> None:
        self.running = False
        self.thread.join(timeout=1.0)
        self.cap.release()

    def actual(self) -> tuple[int, int, float]:
        return (
            int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            float(self.cap.get(cv2.CAP_PROP_FPS)),
        )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--fourcc", default="MJPG", help="MJPG (fast) or YUYV (raw)")
    args = p.parse_args()

    grabber = CameraGrabber(args.device, args.width, args.height, args.fps, args.fourcc)
    w, h, fps = grabber.actual()
    print(f"capture: {w}x{h} @ {fps:.1f} fps  fourcc={args.fourcc}")

    win = "camera"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(win, w, h)

    snapshots_dir = Path(__file__).parent / "snapshots"
    last_id = -1
    t_prev = time.perf_counter()
    fps_smooth = 0.0
    fullscreen = False

    try:
        while True:
            fid, frame = grabber.read()
            if frame is None or fid == last_id:
                # no new frame yet — yield without burning CPU
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
                continue
            last_id = fid

            now = time.perf_counter()
            dt = now - t_prev
            t_prev = now
            inst = 1.0 / dt if dt > 0 else 0.0
            fps_smooth = inst if fps_smooth == 0 else fps_smooth * 0.9 + inst * 0.1

            cv2.putText(
                frame,
                f"{fps_smooth:5.1f} fps  {frame.shape[1]}x{frame.shape[0]}",
                (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow(win, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("s"):
                snapshots_dir.mkdir(exist_ok=True)
                path = snapshots_dir / f"{int(time.time())}.png"
                cv2.imwrite(str(path), frame)
                print(f"saved {path}")
            elif key == ord("f"):
                fullscreen = not fullscreen
                cv2.setWindowProperty(
                    win,
                    cv2.WND_PROP_FULLSCREEN,
                    cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL,
                )
    finally:
        grabber.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
