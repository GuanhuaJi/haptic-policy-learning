#!/usr/bin/env python3
"""Analyze send_video_nearest_stride1 deployment results."""
from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_ROOT = REPO_ROOT / "send_video_nearest_stride1"
OUTPUT_DIR = REPO_ROOT / "dataset"
EPISODE_GROUPS = ("40", "60", "80")


@dataclass(frozen=True)
class Condition:
    key: str
    label: str
    color: str
    marker: str


CONDITIONS = (
    Condition("haptic", "Haptic", "#2E7D5B", "o"),
    Condition("nonhaptic", "Nonhaptic", "#5369A6", "s"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", type=Path, default=MODEL_ROOT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    return parser.parse_args()


def model_dir(model_root: Path, condition: Condition, episode_group: str) -> Path:
    if episode_group == "80" and condition.key == "haptic":
        return model_root / "fanuc_haptic_random_80eps_video_nearest_stride1"
    if episode_group == "80" and condition.key == "nonhaptic":
        return model_root / f"fanuc_{condition.key}_all_video_nearest_stride1"
    return model_root / f"fanuc_{condition.key}_random_{episode_group}eps_video_nearest_stride1"


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def outcome_label(episode_dir: Path) -> str | None:
    outcome_path = episode_dir / "outcome.json"
    if outcome_path.exists():
        try:
            outcome = read_json(outcome_path)
        except (OSError, json.JSONDecodeError):
            return None
        label = str(outcome.get("label", "")).lower()
        if label == "success" or outcome.get("succeeded") is True:
            return "success"
        if label == "failure" or outcome.get("succeeded") is False:
            return "failure"

    name = episode_dir.name.lower()
    if name.startswith("success_"):
        return "success"
    if name.startswith(("fail_", "failure_")):
        return "failure"
    return None


def force_magnitude(row: dict[str, str]) -> float:
    if row.get("force_magnitude_N", "") != "":
        return float(row["force_magnitude_N"])
    fx = float(row["Fx_N"])
    fy = float(row["Fy_N"])
    fz = float(row["Fz_N"])
    return math.sqrt(fx * fx + fy * fy + fz * fz)


def read_force_values(path: Path) -> np.ndarray:
    if not path.exists():
        return np.asarray([], dtype=np.float64)
    values: list[float] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            try:
                values.append(force_magnitude(row))
            except (KeyError, ValueError):
                continue
    return np.asarray(values, dtype=np.float64)


def read_force_trace_gt_threshold(path: Path, threshold_n: float) -> tuple[np.ndarray, np.ndarray]:
    if not path.exists():
        return np.asarray([], dtype=np.float64), np.asarray([], dtype=np.float64)

    times: list[float] = []
    values: list[float] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            try:
                times.append(float(int(row["t_perf_ns"])) / 1e9)
                values.append(force_magnitude(row))
            except (KeyError, ValueError):
                continue

    if not times:
        return np.asarray([], dtype=np.float64), np.asarray([], dtype=np.float64)

    t = np.asarray(times, dtype=np.float64)
    f = np.asarray(values, dtype=np.float64)
    keep = f > threshold_n
    if not np.any(keep):
        return np.asarray([], dtype=np.float64), np.asarray([], dtype=np.float64)

    kept_t = t[keep]
    return kept_t - kept_t[0], f[keep]


def collect_stats(model_root: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for condition in CONDITIONS:
        for episode_group in EPISODE_GROUPS:
            model_path = model_dir(model_root, condition, episode_group)
            deploy_root = model_path / "deploy_recordings"
            episode_dirs = sorted(path for path in deploy_root.iterdir() if path.is_dir()) if deploy_root.exists() else []
            success = 0
            failure = 0
            unlabeled = 0
            success_force_arrays: list[np.ndarray] = []
            success_with_force = 0

            for episode_dir in episode_dirs:
                label = outcome_label(episode_dir)
                if label == "success":
                    success += 1
                    force = read_force_values(episode_dir / "robot_force.csv")
                    if force.size:
                        success_force_arrays.append(force)
                        success_with_force += 1
                elif label == "failure":
                    failure += 1
                else:
                    unlabeled += 1

            labeled = success + failure
            force_values = np.concatenate(success_force_arrays) if success_force_arrays else np.asarray([], dtype=np.float64)
            rows.append(
                {
                    "condition": condition.label,
                    "condition_key": condition.key,
                    "episode_group": episode_group,
                    "model_dir": str(model_path),
                    "deploy_episodes": len(episode_dirs),
                    "labeled": labeled,
                    "success": success,
                    "failure": failure,
                    "unlabeled": unlabeled,
                    "success_rate": success / labeled if labeled else float("nan"),
                    "success_episodes_with_force": success_with_force,
                    "force_samples_success_only": int(force_values.size),
                    "force_mean_success_only_N": float(np.mean(force_values)) if force_values.size else float("nan"),
                    "force_std_success_only_N": float(np.std(force_values)) if force_values.size else float("nan"),
                }
            )
    return rows


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    fieldnames = [
        "condition",
        "condition_key",
        "episode_group",
        "deploy_episodes",
        "labeled",
        "success",
        "failure",
        "unlabeled",
        "success_rate",
        "success_episodes_with_force",
        "force_samples_success_only",
        "force_mean_success_only_N",
        "force_std_success_only_N",
        "model_dir",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def rows_for(rows: list[dict[str, object]], condition: Condition) -> list[dict[str, object]]:
    return [row for row in rows if row["condition_key"] == condition.key]


def plot_summary(path: Path, rows: list[dict[str, object]]) -> None:
    x = np.arange(len(EPISODE_GROUPS), dtype=np.float64)
    fig, (ax_success, ax_force) = plt.subplots(1, 2, figsize=(13.0, 5.0), dpi=170)

    for condition in CONDITIONS:
        cond_rows = rows_for(rows, condition)
        success_rates = np.asarray([100.0 * float(row["success_rate"]) for row in cond_rows], dtype=np.float64)
        means = np.asarray([float(row["force_mean_success_only_N"]) for row in cond_rows], dtype=np.float64)
        stds = np.asarray([float(row["force_std_success_only_N"]) for row in cond_rows], dtype=np.float64)
        count_labels = [f"{int(row['success'])}/{int(row['labeled'])}" for row in cond_rows]

        ax_success.plot(
            x,
            success_rates,
            marker=condition.marker,
            linewidth=2.5,
            markersize=7,
            color=condition.color,
            label=condition.label,
        )
        for xi, yi, text in zip(x, success_rates, count_labels):
            if np.isfinite(yi):
                ax_success.text(xi, yi + 2.0, text, ha="center", va="bottom", fontsize=8, color=condition.color)

        ax_force.plot(
            x,
            means,
            marker=condition.marker,
            linewidth=2.5,
            markersize=7,
            color=condition.color,
            label=condition.label,
        )
        ax_force.fill_between(x, np.maximum(0.0, means - stds), means + stds, color=condition.color, alpha=0.18)
        for xi, yi, si in zip(x, means, stds):
            if np.isfinite(yi):
                ax_force.text(
                    xi,
                    yi + 1.1,
                    f"{yi:.1f} +/- {si:.1f} N",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    color=condition.color,
                )

    labels = ["40", "60", "80"]
    ax_success.set_title("Deployment Success Rate")
    ax_success.set_xlabel("Training set")
    ax_success.set_ylabel("Success rate (%)")
    ax_success.set_xticks(x, labels)
    ax_success.set_ylim(0, 105)
    ax_success.grid(True, alpha=0.28)
    ax_success.legend()

    ax_force.set_title("Successful Deployment Force")
    ax_force.set_xlabel("Training set")
    ax_force.set_ylabel("Force magnitude mean +/- std (N)")
    ax_force.set_xticks(x, labels)
    ax_force.set_ylim(0, 80)
    ax_force.grid(True, alpha=0.28)
    ax_force.legend()

    fig.suptitle("send_video_nearest_stride1: Haptic vs Nonhaptic Deployment Results, 40/60/80 Episodes")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_force_traces(path: Path, model_root: Path, threshold_n: float = 2.5) -> None:
    fig, axes = plt.subplots(
        len(EPISODE_GROUPS),
        len(CONDITIONS),
        figsize=(12.5, 10.0),
        dpi=170,
        sharey=True,
    )

    for row_i, episode_group in enumerate(EPISODE_GROUPS):
        for col_i, condition in enumerate(CONDITIONS):
            ax = axes[row_i, col_i]
            deploy_root = model_dir(model_root, condition, episode_group) / "deploy_recordings"
            episode_dirs = sorted(path for path in deploy_root.iterdir() if path.is_dir()) if deploy_root.exists() else []
            plotted = 0
            max_time = 0.0

            for episode_dir in episode_dirs:
                if outcome_label(episode_dir) != "success":
                    continue
                t, f = read_force_trace_gt_threshold(episode_dir / "robot_force.csv", threshold_n)
                if not f.size:
                    continue
                ax.plot(t, f, color=condition.color, alpha=0.32, linewidth=1.0)
                plotted += 1
                max_time = max(max_time, float(t[-1]))

            ax.set_title(f"{condition.label}, {episode_group} eps ({plotted} success)")
            ax.set_ylim(0, 80)
            if max_time > 0:
                ax.set_xlim(0, max_time)
            ax.grid(True, alpha=0.25)
            if col_i == 0:
                ax.set_ylabel("Force magnitude (N)")
            if row_i == len(EPISODE_GROUPS) - 1:
                ax.set_xlabel(f"Time after first F > {threshold_n:g} N sample (s)")

    fig.suptitle(f"send_video_nearest_stride1 Successful Deployment Force Traces, F > {threshold_n:g} N", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    model_root = args.model_root.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = collect_stats(model_root)
    csv_path = output_dir / "deployment_video_nearest_stride1_40_60_80_haptic_vs_nonhaptic_summary.csv"
    plot_path = output_dir / "deployment_video_nearest_stride1_40_60_80_haptic_vs_nonhaptic_success_rate_and_force.png"
    trace_plot_path = output_dir / "deployment_video_nearest_stride1_40_60_80_haptic_vs_nonhaptic_success_force_traces_gt2p5N.png"
    write_csv(csv_path, rows)
    plot_summary(plot_path, rows)
    plot_force_traces(trace_plot_path, model_root)

    for row in rows:
        print(
            f"{row['condition_key']} {row['episode_group']}: "
            f"success={row['success']}/{row['labeled']} "
            f"({100.0 * float(row['success_rate']):.1f}%), "
            f"force={float(row['force_mean_success_only_N']):.3f} "
            f"+/- {float(row['force_std_success_only_N']):.3f} N"
        )
    print(f"Wrote {csv_path}")
    print(f"Wrote {plot_path}")
    print(f"Wrote {trace_plot_path}")


if __name__ == "__main__":
    main()
