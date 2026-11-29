#!/usr/bin/env python
"""Temporally crop episode videos to frames where |F| >= threshold (1.0/1.5/2.0 N).
Overlays |F| (N) on each kept frame. Writes with imageio. For eyeballing which
force threshold best matches 'in contact'.
"""
import csv, os, sys
import numpy as np
import imageio.v2 as imageio
import cv2

TASK_DIR = "/home/guanhua/draw_data/square_haptic"
OUT_DIR  = "/home/guanhua/contact_crops/square_haptic"
CAM = "external"
THRS = [1.0, 1.5, 2.0]
FPS = 30
N_EP = 10

def col(rows, n): return np.array([float(r[n]) for r in rows])

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    eps = sorted(d for d in os.listdir(TASK_DIR) if d.startswith("episode_"))[:N_EP]
    for ep in eps:
        epd = os.path.join(TASK_DIR, ep)
        rc = list(csv.DictReader(open(os.path.join(epd, "robot_control.csv"))))
        rt = col(rc, "t_perf_ns")
        Fmag = np.sqrt(col(rc,"corrected_Fx_N")**2 + col(rc,"corrected_Fy_N")**2 + col(rc,"corrected_Fz_N")**2)
        fr = list(csv.DictReader(open(os.path.join(epd, f"{CAM}_frames.csv"))))
        ft = col(fr, "t_capture_perf_ns")
        # force per video frame: nearest robot row by time
        idx = np.searchsorted(rt, ft); idx = np.clip(idx, 0, len(rt)-1)
        left = np.clip(idx-1, 0, len(rt)-1)
        choose_left = np.abs(rt[left]-ft) < np.abs(rt[idx]-ft)
        idx = np.where(choose_left, left, idx)
        fmag_per_frame = Fmag[idx]

        reader = imageio.get_reader(os.path.join(epd, f"{CAM}.mp4"), "ffmpeg")
        writers = {thr: imageio.get_writer(
            os.path.join(OUT_DIR, f"{ep}_gt{thr:.1f}.mp4"), fps=FPS, macro_block_size=None)
            for thr in THRS}
        kept = {thr: 0 for thr in THRS}
        nframes = len(ft)
        for i, frame in enumerate(reader):
            if i >= nframes: break
            f = float(fmag_per_frame[i])
            img = frame.copy()
            cv2.putText(img, f"|F|={f:.2f}N  f{i}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2, cv2.LINE_AA)
            for thr, w in writers.items():
                if f >= thr:
                    w.append_data(img); kept[thr] += 1
        reader.close()
        for w in writers.values(): w.close()
        print(f"{ep}: total_frames={nframes}  kept >1.0:{kept[1.0]}  >1.5:{kept[1.5]}  >2.0:{kept[2.0]}", flush=True)
    print(f"DONE -> {OUT_DIR}")

if __name__ == "__main__":
    main()
