#!/usr/bin/env python3
"""Evaluate post-hoc no-reset accumulation of frozen model probabilities."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from train_compare import (
    DEFAULT_HAPTIC,
    DEFAULT_NONHAPTIC,
    TinyCausalMLP,
    evaluate,
    load_episodes,
    predict_model,
)


DEFAULT_RESULTS_ROOT = Path(__file__).resolve().parent / "results"
DEFAULT_TOLERANCES = (0.2, 0.5, 1.0, 2.0)


def accumulate_probability(probability: np.ndarray) -> np.ndarray:
    """Compute C_t = C_(t-1) + (1 - C_(t-1)) * p_t without resetting."""
    probability = np.clip(np.asarray(probability, dtype=np.float64), 0.0, 1.0)
    accumulated = np.empty_like(probability)
    cumulative = 0.0
    for index, value in enumerate(probability):
        cumulative += (1.0 - cumulative) * float(value)
        accumulated[index] = cumulative
    return accumulated


def transformed_predictions(predictions: dict[str, dict]) -> dict[str, dict]:
    output = {}
    for key, item in predictions.items():
        transformed = dict(item)
        transformed["probability"] = accumulate_probability(item["probability"])
        output[key] = transformed
    return output


def probability_scores(predictions: dict[str, dict], transition_window_sec: float) -> dict[str, float]:
    labels, probabilities, near_labels, near_probabilities = [], [], [], []
    snapshots = {-3.0: [], -1.0: [], 0.0: []}
    episode_brier = []
    curve_squared_error_sec = []
    curve_absolute_error_sec = []
    monotonic_decrease_rate = []
    for item in predictions.values():
        y = np.asarray(item["label"], dtype=np.float64)
        p = np.asarray(item["probability"], dtype=np.float64)
        time = np.asarray(item["time"], dtype=np.float64)
        split_time = float(item["split_time"])
        mask = np.abs(time - split_time) <= transition_window_sec
        labels.append(y)
        probabilities.append(p)
        near_labels.append(y[mask])
        near_probabilities.append(p[mask])
        squared_error = (p - y) ** 2
        dt = float(np.median(np.diff(time))) if len(time) > 1 else 0.1
        episode_brier.append(float(np.mean(squared_error)))
        curve_squared_error_sec.append(float(dt * np.sum(squared_error)))
        curve_absolute_error_sec.append(float(dt * np.sum(np.abs(p - y))))
        monotonic_decrease_rate.append(float(np.mean(np.diff(p) < 0)) if len(p) > 1 else 0.0)
        for offset in snapshots:
            snapshots[offset].append(float(np.interp(split_time + offset, time, p)))
    y = np.concatenate(labels)
    p = np.concatenate(probabilities)
    near_y = np.concatenate(near_labels)
    near_p = np.concatenate(near_probabilities)
    epsilon = 1e-7
    scores = {
        "brier": float(np.mean((p - y) ** 2)),
        "binary_cross_entropy": float(
            -np.mean(y * np.log(np.clip(p, epsilon, 1.0)) + (1.0 - y) * np.log(np.clip(1.0 - p, epsilon, 1.0)))
        ),
        "transition_brier": float(np.mean((near_p - near_y) ** 2)),
        "transition_binary_cross_entropy": float(
            -np.mean(
                near_y * np.log(np.clip(near_p, epsilon, 1.0))
                + (1.0 - near_y) * np.log(np.clip(1.0 - near_p, epsilon, 1.0))
            )
        ),
    }
    scores.update(
        {
            "episode_macro_brier": float(np.mean(episode_brier)),
            "curve_squared_error_sec": float(np.mean(curve_squared_error_sec)),
            "curve_absolute_error_sec": float(np.mean(curve_absolute_error_sec)),
            "monotonic_decrease_rate": float(np.mean(monotonic_decrease_rate)),
            "probability_at_gt_minus_3s": float(np.mean(snapshots[-3.0])),
            "probability_at_gt_minus_1s": float(np.mean(snapshots[-1.0])),
            "probability_at_gt": float(np.mean(snapshots[0.0])),
        }
    )
    return scores


def add_probability_scores(result: dict, predictions: dict[str, dict], transition_window_sec: float) -> None:
    result["metrics"].update(probability_scores(predictions, transition_window_sec))


def mean_std(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "std": float(array.std(ddof=1)) if len(array) > 1 else 0.0,
    }


def hit_rates(result: dict, tolerances: tuple[float, ...]) -> dict[str, float]:
    errors = np.abs([episode["boundary_error_sec"] for episode in result["episodes"]])
    return {f"hit_at_{tolerance:g}s": float(np.mean(errors <= tolerance)) for tolerance in tolerances}


def aggregate_runs(runs: list[dict], variant: str, tolerances: tuple[float, ...]) -> dict[str, dict[str, float]]:
    metric_names = list(runs[0][variant]["metrics"])
    summary = {
        metric: mean_std([float(run[variant]["metrics"][metric]) for run in runs])
        for metric in metric_names
        if isinstance(runs[0][variant]["metrics"][metric], (int, float))
    }
    for tolerance in tolerances:
        key = f"hit_at_{tolerance:g}s"
        summary[key] = mean_std([hit_rates(run[variant], tolerances)[key] for run in runs])
    return summary


def pm(summary: dict, metric: str, digits: int = 3) -> str:
    return f"{summary[metric]['mean']:.{digits}f} +/- {summary[metric]['std']:.{digits}f}"


def percent_pm(summary: dict, metric: str) -> str:
    return f"{100 * summary[metric]['mean']:.1f} +/- {100 * summary[metric]['std']:.1f}%"


def make_report(output: dict, tolerances: tuple[float, ...]) -> str:
    protocol = output["protocol"]
    lines = [
        "# Post-hoc Accumulated Probability Evaluation",
        "",
        "No model was retrained. Frozen per-sample P(rotation) outputs are transformed causally as:",
        "",
        "`C_t = C_(t-1) + (1 - C_(t-1)) * P_t`, with `C_(-1) = 0` and no reset.",
        "",
        (
            f"The predicted transition is the first {protocol['sample_hz']:g} Hz sample where raw or "
            f"accumulated probability reaches {protocol['decision_threshold']:g}. Values are mean +/- "
            f"sample standard deviation across {len(protocol['seeds'])} seeds."
        ),
        "",
        "## Threshold-free curve evaluation",
        "",
        (
            "GT is the step CDF G_t = 0 before the transition and 1 from the transition onward. "
            "Curve squared error is `dt * sum((P_t - G_t)^2)` per episode; for a valid cumulative "
            "CDF this is the discrete CRPS. No probability threshold is used."
        ),
        "",
        "| Domain | Model | Variant | Macro Brier | Curve squared error / CRPS (s) | CDF L1 area (s) | Decreasing steps |",
        "|---|---:|---|---:|---:|---:|---:|",
    ]
    for domain in ("haptic", "nonhaptic"):
        for size in protocol["model_sizes"]:
            for variant, label in (("raw", "Raw"), ("accumulated", "Accumulated CDF")):
                summary = output[domain][size][variant]
                lines.append(
                    f"| {domain} | {size} | {label} | {pm(summary, 'episode_macro_brier')} | "
                    f"{pm(summary, 'curve_squared_error_sec', 2)} | "
                    f"{pm(summary, 'curve_absolute_error_sec', 2)} | "
                    f"{percent_pm(summary, 'monotonic_decrease_rate')} |"
                )

    lines.extend(
        [
        "",
        "## Classification and probability quality",
        "",
        "| Domain | Model | Variant | Accuracy | Balanced accuracy | ROC AUC | Brier | BCE | Near BA | Near AUC | Near Brier |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for domain in ("haptic", "nonhaptic"):
        for size in protocol["model_sizes"]:
            for variant, label in (("raw", "Raw"), ("accumulated", "Accumulated")):
                summary = output[domain][size][variant]
                lines.append(
                    f"| {domain} | {size} | {label} | {pm(summary, 'accuracy')} | "
                    f"{pm(summary, 'balanced_accuracy')} | {pm(summary, 'roc_auc')} | "
                    f"{pm(summary, 'brier')} | {pm(summary, 'binary_cross_entropy')} | "
                    f"{pm(summary, 'transition_balanced_accuracy')} | "
                    f"{pm(summary, 'transition_roc_auc')} | {pm(summary, 'transition_brier')} |"
                )

    lines.extend(
        [
            "",
            "## Probability around the ground-truth transition",
            "",
            "| Domain | Model | Variant | P at GT-3s | P at GT-1s | P at GT | Signed timing error (s) |",
            "|---|---:|---|---:|---:|---:|---:|",
        ]
    )
    for domain in ("haptic", "nonhaptic"):
        for size in protocol["model_sizes"]:
            for variant, label in (("raw", "Raw"), ("accumulated", "Accumulated")):
                summary = output[domain][size][variant]
                lines.append(
                    f"| {domain} | {size} | {label} | {pm(summary, 'probability_at_gt_minus_3s')} | "
                    f"{pm(summary, 'probability_at_gt_minus_1s')} | {pm(summary, 'probability_at_gt')} | "
                    f"{pm(summary, 'boundary_signed_error_sec', 2)} |"
                )

    hit_headers = " | ".join(f"Hit@{tolerance:g}s" for tolerance in tolerances)
    lines.extend(
        [
            "",
            "## Transition-time localization",
            "",
            f"| Domain | Model | Variant | MAE (s) | Median AE (s) | P90 AE (s) | {hit_headers} |",
            "|---|---:|---|---:|---:|---:|" + "---:|" * len(tolerances),
        ]
    )
    for domain in ("haptic", "nonhaptic"):
        for size in protocol["model_sizes"]:
            for variant, label in (("raw", "Raw"), ("accumulated", "Accumulated")):
                summary = output[domain][size][variant]
                hits = " | ".join(percent_pm(summary, f"hit_at_{tolerance:g}s") for tolerance in tolerances)
                lines.append(
                    f"| {domain} | {size} | {label} | {pm(summary, 'boundary_mae_sec', 2)} | "
                    f"{pm(summary, 'boundary_median_abs_error_sec', 2)} | "
                    f"{pm(summary, 'boundary_p90_abs_error_sec', 2)} | {hits} |"
                )

    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "Accumulation is evaluated exactly as specified. Because it has no reset or leakage, every positive value permanently increases C_t; the measured results above determine whether this helps the frozen state probabilities.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--haptic-root", type=Path, default=DEFAULT_HAPTIC)
    parser.add_argument("--nonhaptic-root", type=Path, default=DEFAULT_NONHAPTIC)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--tolerances", type=float, nargs="+", default=list(DEFAULT_TOLERANCES))
    args = parser.parse_args()
    tolerances = tuple(sorted(set(float(value) for value in args.tolerances)))
    if not tolerances or tolerances[0] <= 0:
        raise ValueError("All tolerances must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device(
        "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    )

    results_root = args.results_root.resolve()
    saved_results = json.loads((results_root / "results.json").read_text())
    protocol = saved_results["protocol"]
    sample_hz = float(protocol["sample_hz"])
    history = int(protocol["history_samples"])
    threshold = float(protocol["decision_threshold"])
    transition_window = float(protocol["transition_window_sec"])
    seeds = [int(seed) for seed in protocol["seeds"]]
    model_sizes = list(protocol["model_sizes"])
    output = {
        "protocol": {
            "sample_hz": sample_hz,
            "history_samples": history,
            "decision_threshold": threshold,
            "transition_window_sec": transition_window,
            "seeds": seeds,
            "model_sizes": model_sizes,
            "accumulation": "C_t = C_(t-1) + (1 - C_(t-1)) * P_t; C_(-1) = 0; no reset",
        }
    }

    for domain, dataset_root in (("haptic", args.haptic_root), ("nonhaptic", args.nonhaptic_root)):
        episodes, _ = load_episodes(dataset_root, sample_hz, history)
        output[domain] = {}
        for size in model_sizes:
            runs = []
            for seed in seeds:
                checkpoint = torch.load(
                    results_root / f"{domain}_{size}_seed{seed}.pt",
                    map_location=device,
                    weights_only=False,
                )
                metadata = checkpoint["metadata"]
                model = TinyCausalMLP(history, tuple(metadata["hidden_dims"])).to(device)
                model.load_state_dict(checkpoint["model_state_dict"])
                raw_predictions = predict_model(
                    model,
                    episodes,
                    "test",
                    history,
                    np.asarray(checkpoint["feature_mean"], dtype=np.float32),
                    np.asarray(checkpoint["feature_std"], dtype=np.float32),
                    device,
                    args.batch_size,
                )
                accumulated_predictions = transformed_predictions(raw_predictions)
                raw_result = evaluate(raw_predictions, threshold, transition_window)
                accumulated_result = evaluate(accumulated_predictions, threshold, transition_window)
                add_probability_scores(raw_result, raw_predictions, transition_window)
                add_probability_scores(accumulated_result, accumulated_predictions, transition_window)
                raw_result["metrics"]["boundary_signed_error_sec"] = float(
                    np.mean([episode["boundary_error_sec"] for episode in raw_result["episodes"]])
                )
                accumulated_result["metrics"]["boundary_signed_error_sec"] = float(
                    np.mean([episode["boundary_error_sec"] for episode in accumulated_result["episodes"]])
                )
                runs.append({"seed": seed, "raw": raw_result, "accumulated": accumulated_result})
                print(
                    f"[{domain}][{size}][seed={seed}] raw MAE="
                    f"{raw_result['metrics']['boundary_mae_sec']:.3f}s accumulated MAE="
                    f"{accumulated_result['metrics']['boundary_mae_sec']:.3f}s",
                    flush=True,
                )
            output[domain][size] = {
                "raw": aggregate_runs(runs, "raw", tolerances),
                "accumulated": aggregate_runs(runs, "accumulated", tolerances),
                "runs": runs,
            }

    json_path = results_root / "accumulated_probability_results.json"
    report_path = results_root / "ACCUMULATED_PROBABILITY.md"
    json_path.write_text(json.dumps(output, indent=2) + "\n")
    report_path.write_text(make_report(output, tolerances))
    print(f"Wrote {json_path}")
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
