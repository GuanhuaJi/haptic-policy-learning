#!/usr/bin/env python3
"""Bare-minimum RealSense recorder to isolate hardware vs. program problems.

Opens each connected RealSense camera, streams color at 640x480x30 (same as the
recorder), records to an mp4 + a timestamps CSV, and prints per-camera FPS plus
stall warnings. NOTHING else -- no robot, no batch, no UI window, no shared
locks. One dedicated thread per camera doing a blocking wait_for_frames (the
recommended RealSense pattern).

If a camera still stalls / loses the stream here, the problem is hardware
(USB port/cable/power/bandwidth). If this runs clean but the full recorder
stalls, the problem is the main program.

    python minimal_camera_test.py                 # all cameras, until Ctrl-C
    python minimal_camera_test.py --duration 120  # record 120 s then stop
    python minimal_camera_test.py --serial 349422070607   # just one camera
    python minimal_camera_test.py --out /tmp/rs_test
"""
from __future__ import annotations

import argparse
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pyrealsense2 as rs

WIDTH, HEIGHT, FPS = 640, 480, 30
STALL_WARN_S = 1.0  # warn if no frame for this long


def stream_camera(serial: str, name: str, out_dir: Path, stop_evt: threading.Event) -> None:
    pipeline = rs.pipeline()
    cfg = rs.config()
    cfg.enable_device(serial)
    cfg.enable_stream(rs.stream.color, WIDTH, HEIGHT, rs.format.bgr8, FPS)
    profile = pipeline.start(cfg)
    actual = profile.get_stream(rs.stream.color).as_video_stream_profile()
    print(f"[{name}] started serial={serial}  {actual.width()}x{actual.height()}@{actual.fps()}")

    writer = cv2.VideoWriter(str(out_dir / f"{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (WIDTH, HEIGHT))
    ts = (out_dir / f"{name}_frames.csv").open("w")
    ts.write("frame_index,t_wall_ns,rs_timestamp_ms\n")

    n = 0
    stalls = 0
    max_gap_s = 0.0
    last_frame = time.perf_counter()
    window_start = last_frame
    window_frames = 0
    try:
        while not stop_evt.is_set():
            ok, frames = pipeline.try_wait_for_frames(2000)  # block up to 2 s
            now = time.perf_counter()
            if not ok:
                gap = now - last_frame
                stalls += 1
                max_gap_s = max(max_gap_s, gap)
                print(f"[{name}] !! NO FRAME for {gap:.1f}s  (stall #{stalls})", flush=True)
                continue
            color = frames.get_color_frame()
            if not color:
                continue
            img = np.array(color.get_data(), copy=True)
            writer.write(img)
            ts.write(f"{n},{time.time_ns()},{color.get_timestamp():.3f}\n")
            n += 1
            window_frames += 1
            gap = now - last_frame
            max_gap_s = max(max_gap_s, gap)
            last_frame = now
            if now - window_start >= 2.0:
                fps = window_frames / (now - window_start)
                print(f"[{name}] {fps:5.1f} fps   frames={n}   max_gap={max_gap_s*1000:.0f}ms   stalls={stalls}", flush=True)
                window_start = now
                window_frames = 0
    finally:
        writer.release()
        ts.close()
        try:
            pipeline.stop()
        except RuntimeError:
            pass
        print(f"[{name}] STOPPED  total_frames={n}  stalls={stalls}  max_gap={max_gap_s*1000:.0f}ms")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--duration", type=float, default=0.0, help="seconds to record (0 = until Ctrl-C)")
    p.add_argument("--serial", action="append", default=None, help="record only this serial (repeatable)")
    p.add_argument("--out", type=Path, default=None, help="output dir (default /tmp/rs_test_<time>)")
    args = p.parse_args()

    ctx = rs.context()
    devices = list(ctx.query_devices())
    if not devices:
        raise SystemExit("No RealSense devices found. (check USB / run ./reset-cameras.sh)")

    selected = []
    for d in devices:
        serial = d.get_info(rs.camera_info.serial_number)
        name = d.get_info(rs.camera_info.name)
        if args.serial and serial not in args.serial:
            continue
        label = name.split()[-1] if name else serial  # e.g. D435 / D405
        selected.append((serial, f"{label}_{serial[-4:]}"))
    if not selected:
        raise SystemExit(f"No cameras matched --serial {args.serial}")

    out_dir = args.out or Path(f"/tmp/rs_test_{time.strftime('%Y%m%d-%H%M%S')}")
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Recording {len(selected)} camera(s) -> {out_dir}")
    for serial, name in selected:
        print(f"  {name}  (serial {serial})")
    print("Watch the fps / stall lines below. Ctrl-C to stop.\n")

    stop_evt = threading.Event()
    threads = [
        threading.Thread(target=stream_camera, args=(serial, name, out_dir, stop_evt), name=name, daemon=True)
        for serial, name in selected
    ]
    for t in threads:
        t.start()

    try:
        if args.duration > 0:
            time.sleep(args.duration)
        else:
            while any(t.is_alive() for t in threads):
                time.sleep(0.5)
    except KeyboardInterrupt:
        print("\nCtrl-C -- stopping...")
    finally:
        stop_evt.set()
        for t in threads:
            t.join(timeout=5.0)
    print(f"\nDone. Files in {out_dir}")


if __name__ == "__main__":
    main()
