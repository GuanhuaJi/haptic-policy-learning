#!/usr/bin/env python3
"""Re-evaluate saved force-model checkpoints with a fixed first-crossing threshold."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from train_compare import (
    DEFAULT_HAPTIC,
    DEFAULT_NONHAPTIC,
    TinyCausalMLP,
    aggregate_seed_metrics,
    evaluate,
    load_episodes,
    make_report,
    plot_comparison,
    predict_model,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--haptic-root", type=Path, default=DEFAULT_HAPTIC)
    parser.add_argument("--nonhaptic-root", type=Path, default=DEFAULT_NONHAPTIC)
    parser.add_argument("--results-root", type=Path, default=Path(__file__).resolve().parent / "results")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    if not 0 < args.threshold < 1:
        raise ValueError("--threshold must be strictly between 0 and 1")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device(
        "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    )
    results_root = args.results_root.resolve()
    result_path = results_root / "results.json"
    results = json.loads(result_path.read_text())
    protocol = results["protocol"]
    sample_hz = float(protocol["sample_hz"])
    history = int(protocol["history_samples"])
    transition_window = float(protocol["transition_window_sec"])
    seeds = [int(seed) for seed in protocol["seeds"]]
    model_sizes = list(protocol["model_sizes"])

    protocol["decision_threshold"] = args.threshold
    protocol["boundary_definition"] = "first sampled time where P(rotation) >= decision_threshold"
    protocol["boundary_resolution_sec"] = 1.0 / sample_hz

    for domain, dataset_root in (("haptic", args.haptic_root), ("nonhaptic", args.nonhaptic_root)):
        episodes, _ = load_episodes(dataset_root, sample_hz, history)
        for size in model_sizes:
            runs = results[domain]["force_models"][size]["runs"]
            runs_by_seed = {int(run["seed"]): run for run in runs}
            for seed in seeds:
                checkpoint = torch.load(
                    results_root / f"{domain}_{size}_seed{seed}.pt",
                    map_location=device,
                    weights_only=False,
                )
                metadata = checkpoint["metadata"]
                model = TinyCausalMLP(history, tuple(metadata["hidden_dims"])).to(device)
                model.load_state_dict(checkpoint["model_state_dict"])
                mean = np.asarray(checkpoint["feature_mean"], dtype=np.float32)
                std = np.asarray(checkpoint["feature_std"], dtype=np.float32)
                validation = predict_model(model, episodes, "validation", history, mean, std, device, args.batch_size)
                test = predict_model(model, episodes, "test", history, mean, std, device, args.batch_size)
                run = runs_by_seed[seed]
                run["validation"] = evaluate(validation, args.threshold, transition_window)
                run["test"] = evaluate(test, args.threshold, transition_window)
                print(
                    f"[{domain}][{size}] seed={seed} fixed-threshold MAE="
                    f"{run['test']['metrics']['boundary_mae_sec']:.3f}s",
                    flush=True,
                )
            results[domain]["force_models"][size]["summary"] = aggregate_seed_metrics(runs)

    result_path.write_text(json.dumps(results, indent=2) + "\n")
    plot_comparison(results, results_root)
    report_args = SimpleNamespace(sample_hz=sample_hz, history=history, seeds=seeds)
    (results_root / "REPORT.md").write_text(make_report(results, report_args))
    print(f"Updated fixed-threshold results: {result_path}", flush=True)


if __name__ == "__main__":
    main()
