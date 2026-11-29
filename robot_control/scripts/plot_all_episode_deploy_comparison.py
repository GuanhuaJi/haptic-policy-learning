#!/usr/bin/env python3
"""Compare all-episode haptic and nonhaptic deployment results."""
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


@dataclass(frozen=True)
class ModelCase:
    key: str
    label: str
    train_episodes: int
    model_dir: Path
    color: str


CASES = (
    ModelCase(
        key="haptic",
        label="Haptic feedback",
        train_episodes=94,
        model_dir=REPO_ROOT / "all_episodes_haptic",
        color="#2E7D5B",
    ),
    ModelCase(
        key="nonhaptic",
        label="No haptic feedback",
        train_episodes=80,
        model_dir=REPO_ROOT / "all_episodes_nonhaptic",
        color="#5369A6",
    ),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force-threshold-n", type=float, default=2.5)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "dataset")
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

    name = episode_dir.name.lower()
    if name.startswith("success_"):
        return "success"
    if name.startswith(("fail_", "failure_")):
        return "failure"
    return None


def force_mag(row: dict[str, str]) -> float:
    if row.get("force_magnitude_N", "") != "":
        return float(row["force_magnitude_N"])
    fx = float(row["Fx_N"])
    fy = float(row["Fy_N"])
    fz = float(row["Fz_N"])
    return math.sqrt(fx * fx + fy * fy + fz * fz)


def force_trace_gt_threshold(episode_dir: Path, threshold_n: float) -> tuple[np.ndarray, np.ndarray]:
    csv_path = episode_dir / "robot_force.csv"
    if not csv_path.exists():
        return np.asarray([]), np.asarray([])
    rows = read_csv_rows(csv_path)
    if not rows:
        return np.asarray([]), np.asarray([])

    times = np.asarray([int(row["t_perf_ns"]) for row in rows], dtype=np.float64) / 1e9
    forces = np.asarray([force_mag(row) for row in rows], dtype=np.float64)
    keep = forces > threshold_n
    if not np.any(keep):
        return np.asarray([]), np.asarray([])
    kept_t = times[keep]
    kept_f = forces[keep]
    return kept_t - kept_t[0], kept_f


def summarize_case(case: ModelCase, threshold_n: float) -> dict[str, object]:
    deploy_root = case.model_dir / "deploy_recordings"
    episode_dirs = sorted(path for path in deploy_root.iterdir() if path.is_dir()) if deploy_root.exists() else []
    success_dirs: list[Path] = []
    failure_dirs: list[Path] = []
    unlabeled_dirs: list[Path] = []
    traces: list[tuple[Path, np.ndarray, np.ndarray]] = []
    force_values: list[np.ndarray] = []

    for episode_dir in episode_dirs:
        label = outcome_label(episode_dir)
        if label == "success":
            success_dirs.append(episode_dir)
            t, f = force_trace_gt_threshold(episode_dir, threshold_n)
            if f.size:
                traces.append((episode_dir, t, f))
                force_values.append(f)
        elif label == "failure":
            failure_dirs.append(episode_dir)
        else:
            unlabeled_dirs.append(episode_dir)

    all_force = np.concatenate(force_values) if force_values else np.asarray([])
    labeled = len(success_dirs) + len(failure_dirs)
    return {
        "case": case,
        "train_episodes": case.train_episodes,
        "deploy_episodes": len(episode_dirs),
        "labeled": labeled,
        "success": len(success_dirs),
        "failure": len(failure_dirs),
        "unlabeled": len(unlabeled_dirs),
        "success_rate": len(success_dirs) / labeled if labeled else float("nan"),
        "force_threshold_N": threshold_n,
        "success_episodes_with_force": len(traces),
        "force_samples_gt_threshold_success_only": int(all_force.size),
        "force_mean_gt_threshold_success_only_N": float(np.mean(all_force)) if all_force.size else float("nan"),
        "force_std_gt_threshold_success_only_N": float(np.std(all_force)) if all_force.size else float("nan"),
        "traces": traces,
    }


def save_summary_csv(path: Path, summaries: list[dict[str, object]]) -> None:
    fieldnames = [
        "condition",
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
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for summary in summaries:
            case = summary["case"]
            assert isinstance(case, ModelCase)
            writer.writerow(
                {
                    "condition": case.label,
                    **{key: summary[key] for key in fieldnames if key != "condition"},
                }
            )


def save_summary_plot(path: Path, summaries: list[dict[str, object]], threshold_n: float) -> None:
    labels = [f"{summary['case'].label}\n({summary['train_episodes']} train eps)" for summary in summaries]
    colors = [summary["case"].color for summary in summaries]
    success_rates = [100.0 * float(summary["success_rate"]) for summary in summaries]
    force_means = [float(summary["force_mean_gt_threshold_success_only_N"]) for summary in summaries]
    force_stds = [float(summary["force_std_gt_threshold_success_only_N"]) for summary in summaries]

    fig, (ax_rate, ax_force) = plt.subplots(1, 2, figsize=(11.0, 4.8), dpi=170)
    x = np.arange(len(labels))

    ax_rate.bar(x, success_rates, width=0.55, color=colors)
    ax_rate.set_title("Deployment Success Rate")
    ax_rate.set_ylabel("Success rate (%)")
    ax_rate.set_ylim(0, 105)
    ax_rate.set_xticks(x, labels)
    ax_rate.grid(axis="y", alpha=0.25)
    for xi, yi, summary in zip(x, success_rates, summaries):
        ax_rate.text(
            xi,
            yi + 2.0,
            f"{int(summary['success'])}/{int(summary['labeled'])}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    ax_force.bar(x, force_means, yerr=force_stds, capsize=7, width=0.55, color=colors)
    ax_force.set_title(f"Successful Deployment Force (F > {threshold_n:g} N)")
    ax_force.set_ylabel("Force magnitude mean +/- std (N)")
    ax_force.set_ylim(0, 50)
    ax_force.set_xticks(x, labels)
    ax_force.grid(axis="y", alpha=0.25)
    for xi, yi, summary in zip(x, force_means, summaries):
        ax_force.text(
            xi,
            yi + 1.2,
            f"{yi:.2f} +/- {float(summary['force_std_gt_threshold_success_only_N']):.2f} N",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def save_force_time_plot(path: Path, summaries: list[dict[str, object]], threshold_n: float) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.8), dpi=170, sharey=True)
    for ax, summary in zip(axes, summaries):
        case = summary["case"]
        assert isinstance(case, ModelCase)
        traces = summary["traces"]
        for episode_dir, t, f in traces:
            ax.plot(t, f, color=case.color, alpha=0.28, linewidth=1.0)
        ax.set_title(
            f"{case.label} ({case.train_episodes} train eps)\n"
            f"success={summary['success']}/{summary['labeled']}, "
            f"mean={float(summary['force_mean_gt_threshold_success_only_N']):.2f} N, "
            f"std={float(summary['force_std_gt_threshold_success_only_N']):.2f} N"
        )
        ax.set_xlabel(f"Time after first F > {threshold_n:g} N sample (s)")
        ax.set_ylim(0, 50)
        ax.grid(True, alpha=0.25)
    axes[0].set_ylabel("Force magnitude (N)")
    fig.suptitle(f"Successful Deployment Force Over Time, Filtered to F > {threshold_n:g} N", y=1.02)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    summaries = [summarize_case(case, args.force_threshold_n) for case in CASES]

    save_summary_csv(output_dir / "all_episodes_haptic_vs_nonhaptic_deploy_summary.csv", summaries)
    save_summary_plot(
        output_dir / "deployment_all_episodes_haptic_vs_nonhaptic_success_rate_and_force_gt2p5N.png",
        summaries,
        args.force_threshold_n,
    )
    save_force_time_plot(
        output_dir / "all_episodes_haptic_vs_nonhaptic_force_over_time_gt2p5N.png",
        summaries,
        args.force_threshold_n,
    )

    for summary in summaries:
        case = summary["case"]
        assert isinstance(case, ModelCase)
        print(
            f"{case.label} ({case.train_episodes} train eps): "
            f"success={summary['success']}/{summary['labeled']} "
            f"({100.0 * float(summary['success_rate']):.1f}%), "
            f"force mean={float(summary['force_mean_gt_threshold_success_only_N']):.3f} N, "
            f"std={float(summary['force_std_gt_threshold_success_only_N']):.3f} N"
        )
    print(f"Wrote plots to {output_dir}")


if __name__ == "__main__":
    main()
