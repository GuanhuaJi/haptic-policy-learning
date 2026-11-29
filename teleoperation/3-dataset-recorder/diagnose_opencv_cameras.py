from __future__ import annotations

import time

import cv2


def main() -> None:
    for backend_name, backend in [
        ("ANY", cv2.CAP_ANY),
        ("DSHOW", cv2.CAP_DSHOW),
        ("MSMF", cv2.CAP_MSMF),
    ]:
        print(f"backend {backend_name}")
        for index in range(8):
            cap = cv2.VideoCapture(index, backend)
            if not cap.isOpened():
                cap.release()
                continue
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv2.CAP_PROP_FPS, 30)
            count = 0
            shape = None
            deadline = time.perf_counter() + 2.0
            while time.perf_counter() < deadline:
                ok, frame = cap.read()
                if ok and frame is not None:
                    count += 1
                    shape = frame.shape
            print(f"  index {index}: frames={count} shape={shape}")
            cap.release()


if __name__ == "__main__":
    main()
