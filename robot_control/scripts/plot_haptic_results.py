#!/usr/bin/env python3
"""Generate haptic/no-haptic collection and deployment summary plots."""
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


@dataclass(frozen=True)
class Condition:
    key: str
    label: str
    short_label: str
    batch_dir: Path


REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = REPO_ROOT / "dataset"
TRAIN_EPISODE_COUNTS = (20, 30, 50, 70)
CONDITIONS = (
    Condition(
        key="160130",
        label="with haptic feedback",
        short_label="With haptic",
        batch_dir=DATASET_DIR / "batch_20260601-160130",
    ),
    Condition(
        key="163204",
        label="without haptic feedback",
        short_label="Without haptic",
        batch_dir=DATASET_DIR / "batch_20260601-163204",
    ),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--force-threshold-n", type=float, default=2.5)
    parser.add_argument("--output-dir", type=Path, default=DATASET_DIR)
    parser.add_argument("--show", action="store_true", help="also show plots interactively")
    return parser.parse_args()


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def force_values_from_rows(rows: list[dict[str, str]], threshold_n: float) -> np.ndarray:
    values: list[float] = []
    for row in rows:
        if "force_magnitude_N" in row and row["force_magnitude_N"] != "":
            mag = float(row["force_magnitude_N"])
        else:
            fx = float(row["Fx_N"])
            fy = float(row["Fy_N"])
            fz = float(row["Fz_N"])
            mag = math.sqrt(fx * fx + fy * fy + fz * fz)
        if mag > threshold_n:
            values.append(mag)
    return np.asarray(values, dtype=np.float64)


def force_trace_from_rows(rows: list[dict[str, str]], threshold_n: float) -> tuple[np.ndarray, np.ndarray]:
    if not rows:
        return np.asarray([], dtype=np.float64), np.asarray([], dtype=np.float64)

    times = np.asarray([int(row["t_perf_ns"]) for row in rows], dtype=np.float64) / 1e9
    forces = []
    for row in rows:
        if "force_magnitude_N" in row and row["force_magnitude_N"] != "":
            mag = float(row["force_magnitude_N"])
        else:
            fx = float(row["Fx_N"])
            fy = float(row["Fy_N"])
            fz = float(row["Fz_N"])
            mag = math.sqrt(fx * fx + fy * fy + fz * fz)
        forces.append(mag)

    forces_array = np.asarray(forces, dtype=np.float64)
    keep = forces_array > threshold_n
    if not np.any(keep):
        return np.asarray([], dtype=np.float64), np.asarray([], dtype=np.float64)

    kept_times = times[keep]
    return kept_times - kept_times[0], forces_array[keep]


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


def deployment_dirs(repo_root: Path, condition: Condition, train_episodes: int) -> list[Path]:
    root = (
        repo_root
        / f"fanuc_haptic_20260601_{condition.key}_{train_episodes}eps_delta_dist005"
        / "deploy_recordings"
    )
    if not root.exists():
        return []
    return sorted(path for path in root.iterdir() if path.is_dir())


def collect_deployment_stats(repo_root: Path, threshold_n: float) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for condition in CONDITIONS:
        for train_episodes in TRAIN_EPISODE_COUNTS:
            success = 0
            failure = 0
            unlabeled = 0
            success_force_arrays: list[np.ndarray] = []
            success_with_force = 0

            for episode_dir in deployment_dirs(repo_root, condition, train_episodes):
                label = outcome_label(episode_dir)
                if label == "success":
                    success += 1
                    force_csv = episode_dir / "robot_force.csv"
                    if force_csv.exists():
                        force = force_values_from_rows(read_csv_rows(force_csv), threshold_n)
                        if force.size:
                            success_force_arrays.append(force)
                            success_with_force += 1
                elif label == "failure":
                    failure += 1
                else:
                    unlabeled += 1

            labeled = success + failure
            force_values = np.concatenate(success_force_arrays) if success_force_arrays else np.asarray([])
            rows.append(
                {
                    "condition": condition.label,
                    "batch": condition.key,
                    "train_episodes": train_episodes,
                    "labeled": labeled,
                    "success": success,
                    "failure": failure,
                    "unlabeled": unlabeled,
                    "success_rate": (success / labeled) if labeled else float("nan"),
                    "success_episodes_with_force": success_with_force,
                    "force_threshold_N": threshold_n,
                    "force_samples_gt_threshold_success_only": int(force_values.size),
                    "force_mean_gt_threshold_success_only_N": float(np.mean(force_values)) if force_values.size else float("nan"),
                    "force_std_gt_threshold_success_only_N": float(np.std(force_values)) if force_values.size else float("nan"),
                }
            )
    return rows


def collect_collection_stats(threshold_n: float) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for condition in CONDITIONS:
        metadata = read_json(condition.batch_dir / "batch_metadata.json")
        episodes = metadata.get("episodes", [])
        complete = [ep for ep in episodes if str(ep.get("status", "")) == "complete"]
        total = len(episodes)
        force_arrays: list[np.ndarray] = []
        episodes_with_force = 0
        for ep in complete:
            episode_dir = Path(ep.get("episode_dir") or condition.batch_dir / ep["episode_id"])
            robot_csv = episode_dir / "robot_control.csv"
            if not robot_csv.exists():
                continue
            force = force_values_from_rows(read_csv_rows(robot_csv), threshold_n)
            if force.size:
                force_arrays.append(force)
                episodes_with_force += 1
        force_values = np.concatenate(force_arrays) if force_arrays else np.asarray([])
        rows.append(
            {
                "condition": condition.label,
                "batch": condition.key,
                "total_collected_episodes": total,
                "success_episodes": len(complete),
                "discarded_episodes": total - len(complete),
                "collection_success_rate": (len(complete) / total) if total else float("nan"),
                "success_episodes_with_force": episodes_with_force,
                "force_threshold_N": threshold_n,
                "force_samples_gt_threshold_success_only": int(force_values.size),
                "force_mean_gt_threshold_success_only_N": float(np.mean(force_values)) if force_values.size else float("nan"),
                "force_std_gt_threshold_success_only_N": float(np.std(force_values)) if force_values.size else float("nan"),
            }
        )
    return rows


def collection_success_episode_dirs(condition: Condition) -> list[Path]:
    metadata = read_json(condition.batch_dir / "batch_metadata.json")
    episodes = metadata.get("episodes", [])
    episode_dirs: list[Path] = []
    for ep in episodes:
        if str(ep.get("status", "")) != "complete":
            continue
        episode_dirs.append(Path(ep.get("episode_dir") or condition.batch_dir / ep["episode_id"]))
    return episode_dirs


def rows_for_condition(rows: list[dict[str, object]], condition: Condition) -> list[dict[str, object]]:
    return [row for row in rows if row["batch"] == condition.key]


def save_deployment_success_plot(rows: list[dict[str, object]], output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 5.0), dpi=160)
    for condition, marker in zip(CONDITIONS, ("o", "s")):
        cond_rows = rows_for_condition(rows, condition)
        x = [int(row["train_episodes"]) for row in cond_rows]
        y = [100.0 * float(row["success_rate"]) for row in cond_rows]
        labels = [f"{int(row['success'])}/{int(row['labeled'])}" for row in cond_rows]
        ax.plot(x, y, marker=marker, linewidth=2.5, markersize=7, label=condition.short_label)
        for xi, yi, text in zip(x, y, labels):
            ax.text(xi, yi + 2.2, text, ha="center", va="bottom", fontsize=8)
    ax.set_title("Deployment Success Rate")
    ax.set_xlabel("Training episodes")
    ax.set_ylabel("Success rate (%)")
    ax.set_xticks(TRAIN_EPISODE_COUNTS)
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "deployment_success_rate_haptic_vs_no_haptic.png")
    plt.close(fig)


def save_deployment_force_plot(rows: list[dict[str, object]], output_dir: Path, threshold_n: float) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 5.0), dpi=160)
    for condition, marker in zip(CONDITIONS, ("o", "s")):
        cond_rows = rows_for_condition(rows, condition)
        x = np.asarray([int(row["train_episodes"]) for row in cond_rows], dtype=np.float64)
        mean = np.asarray([float(row["force_mean_gt_threshold_success_only_N"]) for row in cond_rows], dtype=np.float64)
        std = np.asarray([float(row["force_std_gt_threshold_success_only_N"]) for row in cond_rows], dtype=np.float64)
        ax.plot(x, mean, marker=marker, linewidth=2.5, markersize=7, label=condition.short_label)
        ax.fill_between(x, np.maximum(0.0, mean - std), mean + std, alpha=0.18)
    ax.set_title(f"Deployment Force on Successful Runs (F > {threshold_n:g} N)")
    ax.set_xlabel("Training episodes")
    ax.set_ylabel("Force magnitude mean +/- std (N)")
    ax.set_xticks(TRAIN_EPISODE_COUNTS)
    ax.set_ylim(0, 50)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "deployment_force_gt2p5N_success_only_mean_std_lines.png")
    plt.close(fig)


def save_collection_comparison_plot(rows: list[dict[str, object]], output_dir: Path, threshold_n: float) -> None:
    labels = [Condition.short_label for Condition in CONDITIONS]
    success_rates = [100.0 * float(row["collection_success_rate"]) for row in rows]
    means = [float(row["force_mean_gt_threshold_success_only_N"]) for row in rows]
    stds = [float(row["force_std_gt_threshold_success_only_N"]) for row in rows]
    success_counts = [f"{int(row['success_episodes'])}/{int(row['total_collected_episodes'])}" for row in rows]

    fig, (ax_rate, ax_force) = plt.subplots(1, 2, figsize=(10.5, 4.8), dpi=160)
    colors = ["#2E7D5B", "#5369A6"]
    x = np.arange(len(labels))

    ax_rate.bar(x, success_rates, color=colors, width=0.55)
    ax_rate.set_title("Collection Success Rate")
    ax_rate.set_ylabel("Success rate (%)")
    ax_rate.set_xticks(x, labels)
    ax_rate.set_ylim(0, 105)
    ax_rate.grid(True, axis="y", alpha=0.25)
    for xi, yi, text in zip(x, success_rates, success_counts):
        ax_rate.text(xi, yi + 2, text, ha="center", va="bottom", fontsize=9)

    ax_force.bar(x, means, yerr=stds, capsize=7, color=colors, width=0.55)
    ax_force.set_title(f"Collection Force on Success (F > {threshold_n:g} N)")
    ax_force.set_ylabel("Force magnitude mean +/- std (N)")
    ax_force.set_xticks(x, labels)
    ax_force.set_ylim(0, 50)
    ax_force.grid(True, axis="y", alpha=0.25)
    for xi, yi, si in zip(x, means, stds):
        ax_force.text(xi, yi + 1.2, f"{yi:.2f} +/- {si:.2f} N", ha="center", va="bottom", fontsize=8)

    fig.tight_layout()
    fig.savefig(output_dir / "collection_haptic_vs_nonhaptic_success_rate_and_force_gt2p5N.png")
    plt.close(fig)


def save_collection_force_time_plot(
    collection_rows: list[dict[str, object]],
    output_dir: Path,
    threshold_n: float,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8), dpi=170, sharey=True)
    colors = ["#2E7D5B", "#5369A6"]

    for ax, condition, color in zip(axes, CONDITIONS, colors):
        plotted = 0
        for episode_dir in collection_success_episode_dirs(condition):
            robot_csv = episode_dir / "robot_control.csv"
            if not robot_csv.exists():
                continue
            t, f = force_trace_from_rows(read_csv_rows(robot_csv), threshold_n)
            if not f.size:
                continue
            ax.plot(t, f, color=color, alpha=0.24, linewidth=1.0)
            plotted += 1

        row = rows_for_condition(collection_rows, condition)[0]
        ax.set_title(
            f"{condition.short_label}\n"
            f"success={row['success_episodes']}/{row['total_collected_episodes']}, "
            f"traces={plotted}, "
            f"mean={float(row['force_mean_gt_threshold_success_only_N']):.2f} N, "
            f"std={float(row['force_std_gt_threshold_success_only_N']):.2f} N"
        )
        ax.set_xlabel(f"Time after first F > {threshold_n:g} N sample (s)")
        ax.set_ylim(0, 80)
        ax.grid(True, alpha=0.25)

    axes[0].set_ylabel("Force magnitude (N)")
    fig.suptitle(f"Successful Collection Force Over Time, Filtered to F > {threshold_n:g} N", y=1.02)
    fig.tight_layout()
    fig.savefig(output_dir / "collection_haptic_vs_nonhaptic_success_force_traces_gt2p5N.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    repo_root = args.repo_root.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    deployment_rows = collect_deployment_stats(repo_root, args.force_threshold_n)
    collection_rows = collect_collection_stats(args.force_threshold_n)

    write_csv(
        output_dir / "deployment_success_rate_haptic_vs_no_haptic.csv",
        deployment_rows,
        ["condition", "train_episodes", "labeled", "success", "failure", "unlabeled", "success_rate"],
    )
    write_csv(
        output_dir / "deployment_force_gt2p5N_success_only_summary_table.csv",
        deployment_rows,
        [
            "condition",
            "batch",
            "train_episodes",
            "success",
            "failure",
            "unlabeled",
            "success_episodes_with_force",
            "force_threshold_N",
            "force_samples_gt_threshold_success_only",
            "force_mean_gt_threshold_success_only_N",
            "force_std_gt_threshold_success_only_N",
        ],
    )
    write_csv(
        output_dir / "collection_success_and_force_gt2p5N_comparison_compact.csv",
        collection_rows,
        [
            "condition",
            "batch",
            "total_collected_episodes",
            "success_episodes",
            "discarded_episodes",
            "collection_success_rate",
            "success_episodes_with_force",
            "force_threshold_N",
            "force_samples_gt_threshold_success_only",
            "force_mean_gt_threshold_success_only_N",
            "force_std_gt_threshold_success_only_N",
        ],
    )

    save_deployment_success_plot(deployment_rows, output_dir)
    save_deployment_force_plot(deployment_rows, output_dir, args.force_threshold_n)
    save_collection_comparison_plot(collection_rows, output_dir, args.force_threshold_n)
    save_collection_force_time_plot(collection_rows, output_dir, args.force_threshold_n)

    print(f"Wrote plots and CSV summaries to {output_dir}")
    for row in deployment_rows:
        print(
            f"deployment {row['batch']} {row['train_episodes']}eps: "
            f"success={row['success']}/{row['labeled']}, "
            f"force_mean={float(row['force_mean_gt_threshold_success_only_N']):.3f} N"
        )
    for row in collection_rows:
        print(
            f"collection {row['batch']}: success={row['success_episodes']}/{row['total_collected_episodes']}, "
            f"force_mean={float(row['force_mean_gt_threshold_success_only_N']):.3f} N"
        )

    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
