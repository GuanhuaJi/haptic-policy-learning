#!/usr/bin/env python3
"""Offline camera-health auditor for recorded episodes.

For every episode under the given root(s), inspect the persisted artifacts
(metadata.json, external/wrist_frames.csv, *.mp4, events.csv) and flag episodes
whose camera streams show signs of frame loss, stalls, freezes, or a crashed
recording. Pure post-hoc analysis -- nothing here touches the cameras.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

CAMERAS = ("external", "wrist")

# Thresholds (tunable via CLI).
DEFAULT_COUNT_RATIO = 0.97     # actual/expected below this -> frame deficit
DEFAULT_GAP_S = 0.20           # inter-frame gap above this -> stall (>=6 missed @30fps)
DEFAULT_XCAM_DIVERGENCE = 5    # |external - wrist| frame-count gap above this -> divergence
DEFAULT_FROZEN = 3             # repeated rs_timestamp rows above this -> frozen sensor


def read_frames_csv(path: Path):
    """Return (perf_ns array, rs_ms array, row_count) or None if unreadable."""
    if not path.exists():
        return None
    perf, rs = [], []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if header is None:
            return np.array([]), np.array([]), 0
        for row in reader:
            if len(row) < 4:
                continue
            try:
                perf.append(int(row[2]))
                rs.append(float(row[3]))
            except ValueError:
                continue
    return np.asarray(perf, dtype=np.int64), np.asarray(rs, dtype=np.float64), len(perf)


def mp4_decodable(path: Path) -> bool:
    if not path.exists():
        return False
    cap = cv2.VideoCapture(str(path))
    opened = cap.isOpened()
    ok, frame = cap.read() if opened else (False, None)
    cap.release()
    return bool(opened and ok and frame is not None)


def events_has_end(path: Path) -> bool:
    if not path.exists():
        return False
    try:
        with path.open("r", encoding="utf-8", newline="") as f:
            return any("end" in row for row in csv.reader(f))
    except OSError:
        return False


def audit_episode(ep: Path, args) -> dict:
    reasons: list[str] = []
    info: dict = {"episode": ep.name, "path": str(ep)}

    # --- metadata / crash signatures ---
    meta_path = ep / "metadata.json"
    meta = None
    if not meta_path.exists():
        reasons.append("CRASH:metadata.json missing")
    else:
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            reasons.append("CRASH:metadata.json corrupt")

    fps = float((meta or {}).get("color_fps", 30) or 30)
    duration_s = None
    if meta is not None:
        dur_ns = meta.get("duration_perf_ns") or meta.get("duration_wall_ns")
        if dur_ns:
            duration_s = float(dur_ns) / 1e9
    if meta is not None and "duration_perf_ns" not in meta and "duration_wall_ns" not in meta:
        reasons.append("CRASH:no duration (stop() never ran)")
    if not events_has_end(ep / "events.csv"):
        reasons.append("CRASH:events.csv has no 'end'")

    nominal_dt = 1.0 / fps
    gap_thresh = max(args.gap_s, 3.0 * nominal_dt)

    counts: dict[str, int] = {}
    for cam in CAMERAS:
        res = read_frames_csv(ep / f"{cam}_frames.csv")
        if res is None:
            reasons.append(f"{cam}:frames.csv missing")
            counts[cam] = 0
            continue
        perf, rs, n = res
        counts[cam] = n
        info[f"{cam}_frames"] = n

        if n == 0:
            reasons.append(f"{cam}:zero frames")
        else:
            # frame deficit vs expected (needs a duration)
            if duration_s and duration_s > 0:
                expected = duration_s * fps
                ratio = n / expected
                info[f"{cam}_ratio"] = round(ratio, 3)
                if ratio < args.count_ratio:
                    reasons.append(
                        f"{cam}:frame deficit {n}/{expected:.0f} ({ratio*100:.1f}%)"
                    )
            # inter-frame gaps (host capture clock)
            if perf.size >= 2:
                gaps = np.diff(perf) / 1e9
                max_gap = float(gaps.max())
                n_stall = int((gaps > gap_thresh).sum())
                info[f"{cam}_max_gap_s"] = round(max_gap, 3)
                info[f"{cam}_n_stalls"] = n_stall
                if n_stall > 0:
                    reasons.append(
                        f"{cam}:{n_stall} stall(s), max gap {max_gap*1000:.0f}ms"
                    )
            # frozen sensor: repeated hardware timestamps
            if rs.size >= 2:
                n_frozen = int((np.diff(rs) == 0.0).sum())
                info[f"{cam}_n_frozen"] = n_frozen
                if n_frozen > args.frozen:
                    reasons.append(f"{cam}:{n_frozen} frozen frame(s)")

        # mp4 decodable
        if not mp4_decodable(ep / f"{cam}.mp4"):
            reasons.append(f"{cam}:mp4 missing/undecodable")

    # cross-camera divergence
    if all(counts.get(c, 0) > 0 for c in CAMERAS):
        div = abs(counts["external"] - counts["wrist"])
        info["xcam_divergence"] = div
        if div > args.xcam_divergence:
            reasons.append(f"xcam divergence {div} frames")

    info["ok"] = not reasons
    info["reasons"] = "; ".join(reasons)
    return info


def find_datasets(root: Path) -> list[Path]:
    """A 'dataset' = a dir directly containing episode_* subdirs."""
    datasets = []
    if any(root.glob("episode_*")):
        return [root]
    for child in sorted(p for p in root.iterdir() if p.is_dir()):
        if any(child.glob("episode_*")):
            datasets.append(child)
    return datasets


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path, help="dir containing datasets (or a single dataset)")
    ap.add_argument("--count-ratio", type=float, default=DEFAULT_COUNT_RATIO)
    ap.add_argument("--gap-s", type=float, default=DEFAULT_GAP_S)
    ap.add_argument("--xcam-divergence", type=int, default=DEFAULT_XCAM_DIVERGENCE)
    ap.add_argument("--frozen", type=int, default=DEFAULT_FROZEN)
    ap.add_argument("--csv-out", type=Path, default=None, help="write per-episode CSV here")
    ap.add_argument("--show-ok", action="store_true", help="also print healthy episodes")
    args = ap.parse_args()

    datasets = find_datasets(args.root.expanduser().resolve())
    if not datasets:
        print(f"no datasets with episode_* found under {args.root}", file=sys.stderr)
        return 2

    all_rows: list[dict] = []
    print(f"{'DATASET':<22} {'EPISODES':>8} {'FLAGGED':>8} {'OK':>6}")
    print("-" * 48)
    grand_total = grand_flagged = 0
    flagged_detail: list[tuple[str, dict]] = []

    for ds in datasets:
        eps = sorted(p for p in ds.iterdir() if p.is_dir() and p.name.startswith("episode_"))
        flagged = 0
        for ep in eps:
            info = audit_episode(ep, args)
            info["dataset"] = ds.name
            all_rows.append(info)
            if not info["ok"]:
                flagged += 1
                flagged_detail.append((ds.name, info))
        print(f"{ds.name:<22} {len(eps):>8} {flagged:>8} {len(eps)-flagged:>6}")
        grand_total += len(eps)
        grand_flagged += flagged

    print("-" * 48)
    print(f"{'TOTAL':<22} {grand_total:>8} {grand_flagged:>8} {grand_total-grand_flagged:>6}")

    if flagged_detail:
        print("\n=== FLAGGED EPISODES ===")
        for ds_name, info in flagged_detail:
            print(f"[{ds_name}/{info['episode']}] {info['reasons']}")

    if args.csv_out:
        fields = sorted({k for r in all_rows for k in r})
        with args.csv_out.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(all_rows)
        print(f"\nper-episode CSV -> {args.csv_out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
