#!/usr/bin/env python
"""Square contact-force curves, edge-aligned by angular position around the path.

Each contact sample is mapped to a perimeter progress s in [0,1] by its angle
about the per-episode path centroid (right->top->left->bottom). This aligns the
4 edges across episodes regardless of pen lifts, laps, or segment count.
Traversal direction is normalized (all counterclockwise). Haptic vs non-haptic
are drawn side by side with a shared y-scale. Corners fall at s=0.125/0.375/0.625/0.875.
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

def episode_curve(ep: Path, comp, thresh, nbins):
    f = ep / "robot_control.csv"
    if not f.exists(): return None
    rows = list(csv.DictReader(open(f)))
    if not rows: return None
    col = lambda n: np.array([float(r[n]) for r in rows])
    F = {a: col(f"corrected_F{a}_N") for a in AXES}
    mag = np.sqrt(sum(F[a] ** 2 for a in AXES))
    sig = mag if comp == "mag" else np.abs(F[comp])
    m = (col("cmd_sent") == 1) & (mag >= thresh)
    if m.sum() < 80: return None
    x, y = col("curr_x_m")[m], col("curr_y_m")[m]
    cx, cy = x.mean(), y.mean()
    th = np.arctan2(y - cy, x - cx)            # [-pi, pi]
    s = (th % (2 * np.pi)) / (2 * np.pi)        # [0,1) perimeter progress
    # normalize traversal direction -> counterclockwise (increasing angle)
    dth = np.diff(np.unwrap(th))
    if np.sum(dth) < 0:
        s = (1.0 - s) % 1.0
    fz = sig[m]
    # bin force by perimeter progress
    bins = np.linspace(0, 1, nbins + 1)
    idx = np.clip(np.digitize(s, bins) - 1, 0, nbins - 1)
    out = np.full(nbins, np.nan)
    for b in range(nbins):
        sel = idx == b
        if sel.any(): out[b] = fz[sel].mean()
    return out

def collect(dataset_dir, comp, thresh, nbins):
    curves = [c for c in (episode_curve(ep, comp, thresh, nbins) for ep in discover(dataset_dir)) if c is not None]
    return np.array(curves) if curves else np.empty((0, nbins))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--haptic", default="/home/guanhua/square_haptic")
    ap.add_argument("--nonhaptic", default="/home/guanhua/square_nonhaptic")
    ap.add_argument("--component", default="mag", choices=["mag", "x", "y", "z"])
    ap.add_argument("--thresh", type=float, default=1.0)
    ap.add_argument("--nbins", type=int, default=200)
    ap.add_argument("--out", default="/home/guanhua/robopolicy/runs/square_force_curves.png")
    args = ap.parse_args()

    datasets = [("haptic", Path(args.haptic)), ("non-haptic", Path(args.nonhaptic))]
    data = {lbl: collect(d, args.component, args.thresh, args.nbins) for lbl, d in datasets}
    ymax = max((np.nanmax(c) for c in data.values() if c.size), default=10.0)
    ymax = float(np.ceil(ymax * 1.05))
    x = np.linspace(0, 1, args.nbins)
    comp_lbl = "|F|" if args.component == "mag" else f"|F{args.component}|"
    corners = [0.125, 0.375, 0.625, 0.875]

    fig, axs = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, (lbl, _) in zip(axs, datasets):
        C = data[lbl]
        for c in C:
            ax.plot(x, c, color="tab:blue", alpha=0.15, lw=0.7)
        if C.size:
            m = np.nanmean(C, 0); sd = np.nanstd(C, 0)
            ax.plot(x, m, color="black", lw=2.2, label=f"mean (N={len(C)})")
            ax.fill_between(x, m - sd, m + sd, color="tab:blue", alpha=0.15)
        for cpos in corners:
            ax.axvline(cpos, color="tab:red", ls="--", lw=0.8, alpha=0.6)
        ax.set_title(f"square  {lbl}   (N={len(C)} episodes)")
        ax.set_xlabel("perimeter progress s (0->1); red = corners; quarters = 4 edges")
        ax.set_ylim(0, ymax); ax.grid(alpha=0.3); ax.legend(loc="upper right")
    axs[0].set_ylabel(f"contact force {comp_lbl} (N)")
    fig.suptitle(f"Square edge-aligned force curves  ({comp_lbl}, |F|>={args.thresh}N)  — shared y-scale", y=1.02)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, dpi=130, bbox_inches="tight")
    print(f"saved -> {args.out}")
    for lbl in data:
        C = data[lbl]
        if C.size:
            print(f"  {lbl}: N={len(C)}  mean|F|={np.nanmean(C):.2f}N  edge-to-edge spread(std of mean curve)={np.nanstd(np.nanmean(C,0)):.3f}  "
                  f"avg within-progress std={np.nanmean(np.nanstd(C,0)):.3f}")

if __name__ == "__main__":
    main()
