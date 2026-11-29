#!/usr/bin/env python
"""Overlay contact-segment force curves for haptic vs non-haptic, side by side.

For each dataset: take complete episodes, find the main contact stroke
(|F| >= threshold, longest contiguous run with small-gap merge), normalize its
time to [0,1], resample, and overlay all episodes on one axis. Two datasets are
drawn side-by-side with a SHARED y-scale so smoothness/level are comparable.
"""
from __future__ import annotations
import argparse, csv, glob, json, os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

AXES = ("x", "y", "z")

def discover(dataset_dir: Path, complete_only=True):
    meta = dataset_dir / "batch_metadata.json"
    if complete_only and meta.exists():
        m = json.load(open(meta))
        out = [dataset_dir / str(e["episode_id"]) for e in m.get("episodes", [])
               if str(e.get("status", "")) == "complete" and (dataset_dir / str(e["episode_id"])).is_dir()]
        if out: return sorted(out)
    return sorted(p for p in dataset_dir.glob("episode_*") if p.is_dir())

def force_signal(ep: Path, comp: str):
    f = ep / "robot_control.csv"
    if not f.exists(): return None, None
    rows = list(csv.DictReader(open(f)))
    if not rows: return None, None
    col = lambda n: np.array([float(r[n]) for r in rows])
    cmd = col("cmd_sent")
    F = {a: col(f"corrected_F{a}_N") for a in AXES}
    mag = np.sqrt(sum(F[a] ** 2 for a in AXES))
    sig = mag if comp == "mag" else np.abs(F[comp])
    return sig, (cmd == 1)

def longest_segment(contact, gap):
    idx = np.flatnonzero(contact)
    if idx.size == 0: return None
    runs, s, p = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - p <= gap + 1: p = i
        else: runs.append((s, p + 1)); s = p = i
    runs.append((s, p + 1))
    return max(runs, key=lambda r: r[1] - r[0])

def collect(dataset_dir: Path, comp, thresh, gap, npts, min_len):
    curves = []
    for ep in discover(dataset_dir):
        sig, sel = force_signal(ep, comp)
        if sig is None: continue
        contact = sel & (sig >= thresh)
        seg = longest_segment(contact, gap)
        if seg is None or (seg[1] - seg[0]) < min_len: continue
        s, e = seg
        y = sig[s:e]
        prog = np.linspace(0, 1, len(y))
        curves.append(np.interp(np.linspace(0, 1, npts), prog, y))
    return np.array(curves) if curves else np.empty((0, npts))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--haptic", default="/home/guanhua/line_haptic")
    ap.add_argument("--nonhaptic", default="/home/guanhua/line_nonhaptic")
    ap.add_argument("--component", default="mag", choices=["mag", "x", "y", "z"])
    ap.add_argument("--thresh", type=float, default=1.0)
    ap.add_argument("--gap", type=int, default=38)        # ~0.3s @125Hz
    ap.add_argument("--npts", type=int, default=200)
    ap.add_argument("--min-len", type=int, default=60)
    ap.add_argument("--out", default="/home/guanhua/robopolicy/runs/line_force_curves.png")
    args = ap.parse_args()

    datasets = [("haptic", Path(args.haptic)), ("non-haptic", Path(args.nonhaptic))]
    data = {lbl: collect(d, args.component, args.thresh, args.gap, args.npts, args.min_len) for lbl, d in datasets}

    ymax = max((c.max() for c in data.values() if c.size), default=10.0)
    ymax = float(np.ceil(ymax * 1.05))
    fig, axs = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    x = np.linspace(0, 1, args.npts)
    comp_lbl = "|F|" if args.component == "mag" else f"|F{args.component}|"
    for ax, (lbl, _) in zip(axs, datasets):
        C = data[lbl]
        for c in C:
            ax.plot(x, c, color="tab:blue", alpha=0.18, lw=0.8)
        if C.size:
            m = C.mean(0)
            ax.plot(x, m, color="black", lw=2.2, label=f"mean (N={len(C)})")
            ax.fill_between(x, m - C.std(0), m + C.std(0), color="tab:blue", alpha=0.15)
        ax.set_title(f"line  {lbl}   (N={len(C)} episodes)")
        ax.set_xlabel("normalized stroke progress (0->1)")
        ax.set_ylim(0, ymax); ax.grid(alpha=0.3); ax.legend(loc="upper right")
    axs[0].set_ylabel(f"contact force {comp_lbl} (N)")
    fig.suptitle(f"Line contact-stroke force curves  ({comp_lbl}, |F|>={args.thresh}N)  — shared y-scale", y=1.02)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=130, bbox_inches="tight")
    print(f"saved -> {args.out}")
    for lbl in data:
        C = data[lbl]
        if C.size:
            print(f"  {lbl}: N={len(C)}  mean|F|={C.mean():.2f}N  within-stroke std(mean curve)={C.mean(0).std():.3f}  "
                  f"avg per-episode std={C.std(1).mean():.3f}")

if __name__ == "__main__":
    main()
