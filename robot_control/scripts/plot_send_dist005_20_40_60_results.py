#!/usr/bin/env python3
"""Analyze send_dist005_20_40_60 deployment success and force."""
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
MODEL_ROOT = REPO_ROOT / "send_dist005_20_40_60"
OUTPUT_DIR = REPO_ROOT / "dataset"
TRAIN_EPISODES = (20, 40, 60)
WITH_ALL_TRAIN_TICKS = (20, 40, 60, 80, 94)


@dataclass(frozen=True)
class Condition:
    key: str
    label: str
    short_label: str
    color: str


CONDITIONS = (
    Condition("haptic", "with haptic feedback", "Haptic", "#2E7D5B"),
    Condition("nonhaptic", "without haptic feedback", "Nonhaptic", "#5369A6"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", type=Path, default=MODEL_ROOT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--force-threshold-n", type=float, default=2.5)
    return parser.parse_args()


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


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
        return None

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


def force_values_gt_threshold(csv_path: Path, threshold_n: float) -> np.ndarray:
    if not csv_path.exists():
        return np.asarray([], dtype=np.float64)
    values = [force_magnitude(row) for row in read_csv_rows(csv_path)]
    values = [value for value in values if value > threshold_n]
    return np.asarray(values, dtype=np.float64)


def force_trace_gt_threshold(csv_path: Path, threshold_n: float) -> tuple[np.ndarray, np.ndarray]:
    if not csv_path.exists():
        return np.asarray([], dtype=np.float64), np.asarray([], dtype=np.float64)
    rows = read_csv_rows(csv_path)
    if not rows:
        return np.asarray([], dtype=np.float64), np.asarray([], dtype=np.float64)

    times = np.asarray([int(row["t_perf_ns"]) for row in rows], dtype=np.float64) / 1e9
    forces = np.asarray([force_magnitude(row) for row in rows], dtype=np.float64)
    keep = forces > threshold_n
    if not np.any(keep):
        return np.asarray([], dtype=np.float64), np.asarray([], dtype=np.float64)

    kept_times = times[keep]
    kept_forces = forces[keep]
    return kept_times - kept_times[0], kept_forces


def model_dir(model_root: Path, condition: Condition, train_episodes: int) -> Path:
    return model_root / f"fanuc_{condition.key}_random_{train_episodes}eps_delta_dist005"


def all_episode_model_dir(condition: Condition) -> Path:
    return REPO_ROOT / f"all_episodes_{condition.key}"


def collect_deploy_root_stats(
    condition: Condition,
    train_episodes: int,
    deploy_root: Path,
    model_path: Path,
    threshold_n: float,
) -> dict[str, object]:
    episode_dirs = sorted(path for path in deploy_root.iterdir() if path.is_dir()) if deploy_root.exists() else []
    success = 0
    failure = 0
    unlabeled = 0
    force_arrays: list[np.ndarray] = []
    success_with_force = 0

    for episode_dir in episode_dirs:
        label = outcome_label(episode_dir)
        if label == "success":
            success += 1
            force = force_values_gt_threshold(episode_dir / "robot_force.csv", threshold_n)
            if force.size:
                force_arrays.append(force)
                success_with_force += 1
        elif label == "failure":
            failure += 1
        else:
            unlabeled += 1

    labeled = success + failure
    force_values = np.concatenate(force_arrays) if force_arrays else np.asarray([], dtype=np.float64)
    return {
        "condition": condition.label,
        "condition_key": condition.key,
        "train_episodes": train_episodes,
        "deploy_episodes": len(episode_dirs),
        "labeled": labeled,
        "success": success,
        "failure": failure,
        "unlabeled": unlabeled,
        "success_rate": success / labeled if labeled else float("nan"),
        "force_threshold_N": threshold_n,
        "success_episodes_with_force": success_with_force,
        "force_samples_gt_threshold_success_only": int(force_values.size),
        "force_mean_gt_threshold_success_only_N": float(np.mean(force_values)) if force_values.size else float("nan"),
        "force_std_gt_threshold_success_only_N": float(np.std(force_values)) if force_values.size else float("nan"),
        "model_dir": str(model_path),
    }


def collect_stats(model_root: Path, threshold_n: float) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for condition in CONDITIONS:
        for train_episodes in TRAIN_EPISODES:
            deploy_root = model_dir(model_root, condition, train_episodes) / "deploy_recordings"
            rows.append(collect_deploy_root_stats(condition, train_episodes, deploy_root, model_dir(model_root, condition, train_episodes), threshold_n))
    return rows


def collect_stats_with_all(model_root: Path, threshold_n: float) -> list[dict[str, object]]:
    rows = collect_stats(model_root, threshold_n)
    all_train_episodes = {"haptic": 94, "nonhaptic": 80}
    for condition in CONDITIONS:
        model_path = all_episode_model_dir(condition)
        rows.append(
            collect_deploy_root_stats(
                condition,
                all_train_episodes[condition.key],
                model_path / "deploy_recordings",
                model_path,
                threshold_n,
            )
        )
    return rows


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    fieldnames = [
        "condition",
        "condition_key",
        "train_episodes",
        "deploy_episodes",
        "labeled",
        "success",
        "failure",
        "unlabeled",
        "success_rate",
        "force_threshold_N",
        "success_episodes_with_force",
        "force_samples_gt_threshold_success_only",
        "force_mean_gt_threshold_success_only_N",
        "force_std_gt_threshold_success_only_N",
        "model_dir",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def rows_for(rows: list[dict[str, object]], condition: Condition) -> list[dict[str, object]]:
    return [row for row in rows if row["condition_key"] == condition.key]


def plot_success_rate(
    path: Path,
    rows: list[dict[str, object]],
    train_ticks: tuple[int, ...] = TRAIN_EPISODES,
    title_suffix: str = "",
) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 5.0), dpi=170)
    for condition, marker in zip(CONDITIONS, ("o", "s")):
        cond_rows = rows_for(rows, condition)
        x = [int(row["train_episodes"]) for row in cond_rows]
        y = [100.0 * float(row["success_rate"]) for row in cond_rows]
        labels = [f"{int(row['success'])}/{int(row['labeled'])}" for row in cond_rows]
        ax.plot(x, y, marker=marker, linewidth=2.5, markersize=7, color=condition.color, label=condition.short_label)
        for xi, yi, text in zip(x, y, labels):
            ax.text(xi, yi + 2.0, text, ha="center", va="bottom", fontsize=9)
    ax.set_title(f"send_dist005_20_40_60 Deployment Success Rate{title_suffix}")
    ax.set_xlabel("Random training episodes")
    ax.set_ylabel("Success rate (%)")
    ax.set_xticks(train_ticks)
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_force(
    path: Path,
    rows: list[dict[str, object]],
    threshold_n: float,
    train_ticks: tuple[int, ...] = TRAIN_EPISODES,
    title_suffix: str = "",
) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 5.0), dpi=170)
    for condition, marker, label_offset in zip(CONDITIONS, ("o", "s"), (1.3, -2.1)):
        cond_rows = rows_for(rows, condition)
        x = np.asarray([int(row["train_episodes"]) for row in cond_rows], dtype=np.float64)
        mean = np.asarray([float(row["force_mean_gt_threshold_success_only_N"]) for row in cond_rows], dtype=np.float64)
        std = np.asarray([float(row["force_std_gt_threshold_success_only_N"]) for row in cond_rows], dtype=np.float64)
        ax.plot(x, mean, marker=marker, linewidth=2.5, markersize=7, color=condition.color, label=condition.short_label)
        ax.fill_between(x, np.maximum(0.0, mean - std), mean + std, color=condition.color, alpha=0.18)
        for xi, yi, si in zip(x, mean, std):
            ax.text(
                xi,
                yi + label_offset,
                f"{yi:.1f} +/- {si:.1f} N",
                ha="center",
                va="bottom" if label_offset >= 0 else "top",
                fontsize=8,
                color=condition.color,
            )
    ax.set_title(f"send_dist005_20_40_60 Force on Successful Runs (F > {threshold_n:g} N){title_suffix}")
    ax.set_xlabel("Random training episodes")
    ax.set_ylabel("Force magnitude mean +/- std (N)")
    ax.set_xticks(train_ticks)
    ax.set_ylim(0, 50)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_force_traces_grid(path: Path, model_root: Path, threshold_n: float) -> None:
    fig, axes = plt.subplots(
        len(TRAIN_EPISODES),
        len(CONDITIONS),
        figsize=(12.5, 10.0),
        dpi=170,
        sharey=True,
    )
    for row_i, train_episodes in enumerate(TRAIN_EPISODES):
        for col_i, condition in enumerate(CONDITIONS):
            ax = axes[row_i, col_i]
            deploy_root = model_dir(model_root, condition, train_episodes) / "deploy_recordings"
            episode_dirs = sorted(path for path in deploy_root.iterdir() if path.is_dir()) if deploy_root.exists() else []
            plotted = 0
            max_time = 0.0
            for episode_dir in episode_dirs:
                if outcome_label(episode_dir) != "success":
                    continue
                t, f = force_trace_gt_threshold(episode_dir / "robot_force.csv", threshold_n)
                if not f.size:
                    continue
                ax.plot(t, f, color=condition.color, alpha=0.32, linewidth=1.0)
                plotted += 1
                max_time = max(max_time, float(t[-1]))

            ax.set_title(f"{condition.short_label}, {train_episodes} eps ({plotted} success)")
            ax.set_ylim(0, 50)
            if max_time > 0:
                ax.set_xlim(0, max_time)
            ax.grid(True, alpha=0.25)
            if col_i == 0:
                ax.set_ylabel("Force magnitude (N)")
            if row_i == len(TRAIN_EPISODES) - 1:
                ax.set_xlabel(f"Time after first F > {threshold_n:g} N sample (s)")

    fig.suptitle(f"Per-Episode Successful Deployment Force Over Time (F > {threshold_n:g} N)", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path)
    plt.close(fig)


def plot_force_traces_grid_with_all(path: Path, model_root: Path, threshold_n: float) -> None:
    row_labels = ("20 eps", "40 eps", "60 eps", "all eps")
    fig, axes = plt.subplots(
        len(row_labels),
        len(CONDITIONS),
        figsize=(12.5, 13.0),
        dpi=170,
        sharey=True,
    )
    for row_i, row_label in enumerate(row_labels):
        for col_i, condition in enumerate(CONDITIONS):
            ax = axes[row_i, col_i]
            if row_label == "all eps":
                deploy_root = all_episode_model_dir(condition) / "deploy_recordings"
                title_eps = "94 eps" if condition.key == "haptic" else "80 eps"
            else:
                train_episodes = int(row_label.split()[0])
                deploy_root = model_dir(model_root, condition, train_episodes) / "deploy_recordings"
                title_eps = row_label

            episode_dirs = sorted(path for path in deploy_root.iterdir() if path.is_dir()) if deploy_root.exists() else []
            plotted = 0
            max_time = 0.0
            for episode_dir in episode_dirs:
                if outcome_label(episode_dir) != "success":
                    continue
                t, f = force_trace_gt_threshold(episode_dir / "robot_force.csv", threshold_n)
                if not f.size:
                    continue
                ax.plot(t, f, color=condition.color, alpha=0.32, linewidth=1.0)
                plotted += 1
                max_time = max(max_time, float(t[-1]))

            ax.set_title(f"{condition.short_label}, {title_eps} ({plotted} success)")
            ax.set_ylim(0, 50)
            if max_time > 0:
                ax.set_xlim(0, max_time)
            ax.grid(True, alpha=0.25)
            if col_i == 0:
                ax.set_ylabel("Force magnitude (N)")
            if row_i == len(row_labels) - 1:
                ax.set_xlabel(f"Time after first F > {threshold_n:g} N sample (s)")

    fig.suptitle(f"Per-Episode Successful Deployment Force Over Time With All-Episode Models (F > {threshold_n:g} N)", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    model_root = args.model_root.expanduser().resolve()

    rows = collect_stats(model_root, args.force_threshold_n)
    rows_with_all = collect_stats_with_all(model_root, args.force_threshold_n)
    csv_path = output_dir / "send_dist005_20_40_60_success_force_summary.csv"
    success_plot = output_dir / "deployment_random_20_40_60_haptic_vs_nonhaptic_success_rate.png"
    force_plot = output_dir / "deployment_random_20_40_60_haptic_vs_nonhaptic_success_force_mean_std_gt2p5N.png"
    force_traces_plot = output_dir / "deployment_random_20_40_60_haptic_vs_nonhaptic_success_force_traces_gt2p5N.png"
    csv_path_with_all = output_dir / "send_dist005_20_40_60_with_all_episodes_success_force_summary.csv"
    success_plot_with_all = output_dir / "send_dist005_20_40_60_with_all_episodes_success_rate.png"
    force_plot_with_all = output_dir / "send_dist005_20_40_60_with_all_episodes_force_gt2p5N_success_only.png"
    force_traces_plot_with_all = output_dir / "send_dist005_20_40_60_with_all_episodes_force_over_time_gt2p5N_grid.png"

    write_csv(csv_path, rows)
    plot_success_rate(success_plot, rows)
    plot_force(force_plot, rows, args.force_threshold_n)
    plot_force_traces_grid(force_traces_plot, model_root, args.force_threshold_n)
    write_csv(csv_path_with_all, rows_with_all)
    plot_success_rate(success_plot_with_all, rows_with_all, WITH_ALL_TRAIN_TICKS, " With All-Episode Models")
    plot_force(force_plot_with_all, rows_with_all, args.force_threshold_n, WITH_ALL_TRAIN_TICKS, " With All-Episode Models")
    plot_force_traces_grid_with_all(force_traces_plot_with_all, model_root, args.force_threshold_n)

    for row in rows:
        print(
            f"{row['condition_key']} {row['train_episodes']}eps: "
            f"success={row['success']}/{row['labeled']} "
            f"({100.0 * float(row['success_rate']):.1f}%), "
            f"force={float(row['force_mean_gt_threshold_success_only_N']):.3f} "
            f"+/- {float(row['force_std_gt_threshold_success_only_N']):.3f} N"
        )
    print(f"Wrote {csv_path}")
    print(f"Wrote {success_plot}")
    print(f"Wrote {force_plot}")
    print(f"Wrote {force_traces_plot}")
    print(f"Wrote {csv_path_with_all}")
    print(f"Wrote {success_plot_with_all}")
    print(f"Wrote {force_plot_with_all}")
    print(f"Wrote {force_traces_plot_with_all}")


if __name__ == "__main__":
    main()
