#!/usr/bin/env python3
"""Plot held-out transition-time error for the three model capacities."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


DEFAULT_RESULTS = Path(__file__).resolve().parent / "results" / "results.json"
MODEL_SIZES = ("10k", "50k", "100k")
DOMAINS = (
    ("haptic", "Haptic", "#2563eb"),
    ("nonhaptic", "Non-haptic", "#f97316"),
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "results" / "transition_mae_by_capacity.png",
    )
    args = parser.parse_args()

    results = json.loads(args.results.read_text())
    x = np.arange(len(MODEL_SIZES), dtype=np.float64)
    width = 0.34
    fig, axis = plt.subplots(figsize=(9.2, 5.8))

    upper_values = []
    for domain_index, (domain, label, color) in enumerate(DOMAINS):
        offset = (-0.5 if domain_index == 0 else 0.5) * width
        means = np.asarray(
            [results[domain]["force_models"][size]["summary"]["boundary_mae_sec"]["mean"] for size in MODEL_SIZES]
        )
        stds = np.asarray(
            [results[domain]["force_models"][size]["summary"]["boundary_mae_sec"]["std"] for size in MODEL_SIZES]
        )
        bars = axis.bar(
            x + offset,
            means,
            width,
            yerr=stds,
            capsize=5,
            color=color,
            edgecolor="white",
            linewidth=0.8,
            error_kw={"elinewidth": 1.5, "capthick": 1.5},
            label=label,
            zorder=3,
        )
        upper_values.extend(means + stds)
        for bar, mean, std in zip(bars, means, stds):
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                mean + std + 0.035,
                f"{mean:.2f}\n± {std:.2f} s",
                ha="center",
                va="bottom",
                fontsize=10,
                fontweight="bold",
                color="#172033",
                linespacing=1.05,
            )

    axis.set_xticks(x, MODEL_SIZES)
    axis.set_ylabel("Transition-time MAE vs GT (seconds)")
    axis.set_xlabel("Model size")
    axis.set_title("Transition-Time MAE: Haptic vs. Non-Haptic", pad=14, fontweight="bold")
    axis.set_ylim(0, max(upper_values) * 1.28)
    axis.grid(axis="y", alpha=0.25, zorder=0)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, ncol=2, loc="upper center")
    fig.tight_layout()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(args.output.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(args.output)


if __name__ == "__main__":
    main()
