#!/usr/bin/env python
"""Plot a haptic GUI force-debug CSV next to the source file."""

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path


def read_rows(csv_path: Path) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    with csv_path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            parsed: dict[str, float] = {}
            for key, value in row.items():
                if key is None:
                    continue
                if value is None or value == "":
                    parsed[key] = math.nan
                    continue
                try:
                    parsed[key] = float(value)
                except ValueError:
                    parsed[key] = math.nan
            rows.append(parsed)
    return rows


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: plot-force-debug.py path/to/force-debug-*.csv", file=sys.stderr)
        return 2

    csv_path = Path(sys.argv[1]).resolve()
    if not csv_path.exists():
        print(f"force debug CSV not found: {csv_path}", file=sys.stderr)
        return 2

    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError:
        print("matplotlib is not installed; run: python -m pip install matplotlib", file=sys.stderr)
        return 3

    rows = read_rows(csv_path)
    if not rows:
        print(f"force debug CSV has no data rows: {csv_path}", file=sys.stderr)
        return 4

    t0 = rows[0]["t"]
    t = [r["t"] - t0 for r in rows]

    def col(name: str) -> list[float]:
        return [r.get(name, math.nan) for r in rows]

    plt.rcParams.update(
        {
            "figure.facecolor": "#f8fafc",
            "axes.facecolor": "white",
            "axes.edgecolor": "#cbd5e1",
            "axes.labelcolor": "#334155",
            "xtick.color": "#475569",
            "ytick.color": "#475569",
            "grid.color": "#cbd5e1",
            "font.size": 10,
        }
    )

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(15, 8.2),
        sharex=True,
        constrained_layout=True,
        gridspec_kw={"height_ratios": [4.0, 1.2]},
    )
    fig.suptitle(f"Force Debug Log: {csv_path.name}", fontsize=16, fontweight="bold", color="#0f172a")
    fig.text(
        0.5,
        0.966,
        f"{len(rows)} samples | t = {rows[0]['t']:.3f}..{rows[-1]['t']:.3f}s",
        ha="center",
        color="#475569",
    )

    ax = axes[0]
    ax2 = ax.twinx()

    robot_raw = col("robot_raw_mag")
    robot_used = col("robot_used_mag")
    robot_delta = col("robot_delta_mag")
    relay_mag = col("relay_force_mag")
    haptic_mag = col("haptic_applied_mag")

    ax.plot(t, robot_raw, label="robot sensor raw |F|", color="#64748b", linewidth=1.7, alpha=0.85)
    ax.plot(t, robot_used, label="robot sensor used |F|", color="#0f766e", linewidth=1.7, alpha=0.75)
    ax.plot(t, robot_delta, label="robot sensor delta |F-F0|", color="#2563eb", linewidth=2.4)
    ax2.plot(t, relay_mag, label="relay force |F|", color="#dc2626", linewidth=2.6)
    ax2.plot(t, haptic_mag, label="haptic applied |F|", color="#f97316", linewidth=2.0, alpha=0.85)

    ax.set_ylabel("Robot sensor force magnitude (N)")
    ax2.set_ylabel("Haptic feedback magnitude (N)")
    ax2.tick_params(colors="#9f1239")
    ax.grid(True, alpha=0.6)

    robot_peak = max((v for v in robot_delta if math.isfinite(v)), default=math.nan)
    relay_peak = max((v for v in relay_mag if math.isfinite(v)), default=math.nan)
    haptic_peak = max((v for v in haptic_mag if math.isfinite(v)), default=math.nan)
    ax.text(
        0.012,
        0.955,
        f"Peak robot delta: {robot_peak:.3f} N    Peak relay: {relay_peak:.3f} N    Peak haptic applied: {haptic_peak:.3f} N",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=10,
        color="#0f172a",
        bbox={"facecolor": "white", "edgecolor": "#cbd5e1", "alpha": 0.88, "boxstyle": "round,pad=0.35"},
    )

    lines, labels = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines + lines2, labels + labels2, loc="upper right", ncol=2, fontsize=9, frameon=True)

    ax = axes[1]
    ax.step(t, col("valid"), label="valid / pedal", color="#111827", linewidth=1.5, alpha=0.82, where="post")
    ax.step(t, col("pull"), label="spring pull", color="#9333ea", linewidth=1.5, alpha=0.82, where="post")
    ax.step(t, col("relay"), label="relay enabled", color="#f97316", linewidth=1.5, alpha=0.82, where="post")
    ax.step(t, col("robot_fresh"), label="robot packet fresh", color="#059669", linewidth=1.5, alpha=0.82, where="post")
    ax.set_ylim(-0.08, 1.18)
    ax.set_ylabel("Gates")
    ax.set_xlabel("Time since first sample (s)")
    ax.grid(True, alpha=0.6)
    ax.legend(loc="upper left", ncol=4, fontsize=9, frameon=True)

    for axis in axes:
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)

    output_path = csv_path.with_name(f"{csv_path.stem}-plot.png")
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    print(output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
