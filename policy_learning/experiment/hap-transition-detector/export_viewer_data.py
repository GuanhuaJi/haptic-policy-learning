#!/usr/bin/env python3
"""Export compact test-only ensemble probabilities for the realtime viewer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from make_test_gallery import force_to_video_offset, load_ensemble_predictions
from train_compare import (
    DEFAULT_HAPTIC,
    DEFAULT_NONHAPTIC,
    MODEL_CONFIGS,
    TinyCausalMLP,
    boundary_from_probability,
)


def rounded(values: np.ndarray) -> list[float]:
    return np.round(values.astype(np.float64), 6).tolist()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--haptic-root", type=Path, default=DEFAULT_HAPTIC)
    parser.add_argument("--nonhaptic-root", type=Path, default=DEFAULT_NONHAPTIC)
    parser.add_argument("--results-root", type=Path, default=Path(__file__).resolve().parent / "results")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--model-size", default="100k", choices=["10k", "50k", "100k"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33, 44, 55])
    parser.add_argument("--sample-hz", type=float, default=10.0)
    parser.add_argument("--history", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    results_root = args.results_root.resolve()
    output = args.output.resolve() if args.output else results_root / "viewer_data"
    output.mkdir(parents=True, exist_ok=True)
    parameter_count = sum(
        parameter.numel() for parameter in TinyCausalMLP(args.history, MODEL_CONFIGS[args.model_size]).parameters()
    )

    index = {
        "schema_version": 1,
        "title": "Haptic vs Nonhaptic Test Transition Viewer",
        "test_only": True,
        "split": "test",
        "model_size": args.model_size,
        "parameter_count": parameter_count,
        "seeds": args.seeds,
        "sample_hz": args.sample_hz,
        "history_seconds": args.history / args.sample_hz,
        "domains": {},
    }
    for domain, dataset_root in (("haptic", args.haptic_root), ("nonhaptic", args.nonhaptic_root)):
        predictions, thresholds, entries = load_ensemble_predictions(
            domain,
            dataset_root,
            results_root,
            args.model_size,
            args.seeds,
            args.sample_hz,
            args.history,
            args.batch_size,
            device,
        )
        threshold = float(np.mean(thresholds))
        domain_dir = output / domain
        domain_dir.mkdir(parents=True, exist_ok=True)
        episode_summaries = []
        for key in sorted(entries):
            source = entries[key]
            base = predictions[0][key]
            stack = np.stack([prediction[key]["probability"] for prediction in predictions])
            probability_mean = stack.mean(axis=0)
            true_boundary = float(base["split_time"])
            predicted_boundary = boundary_from_probability(base["time"], probability_mean, threshold)
            episode_dir = dataset_root / source["raw_episode_path"]
            filename = f"{source['batch_id']}__{source['episode_id']}.json"
            payload = {
                "schema_version": 1,
                "domain": domain,
                "split": "test",
                "batch_id": source["batch_id"],
                "episode_id": source["episode_id"],
                "episode_key": key,
                "model_size": args.model_size,
                "parameter_count": parameter_count,
                "seeds": args.seeds,
                "sample_hz": args.sample_hz,
                "history_seconds": args.history / args.sample_hz,
                "threshold": threshold,
                "reviewed_transition_sec": true_boundary,
                "predicted_transition_sec": predicted_boundary,
                "transition_error_sec": predicted_boundary - true_boundary,
                "video_force_offset_sec": force_to_video_offset(episode_dir),
                "time_sec": rounded(np.asarray(base["time"])),
                "probability_mean": rounded(probability_mean),
                "probability_min": rounded(stack.min(axis=0)),
                "probability_max": rounded(stack.max(axis=0)),
            }
            (domain_dir / filename).write_text(json.dumps(payload, separators=(",", ":")) + "\n")
            episode_summaries.append(
                {
                    "batch_id": source["batch_id"],
                    "episode_id": source["episode_id"],
                    "episode_key": key,
                    "prediction_file": f"{domain}/{filename}",
                    "reviewed_transition_sec": true_boundary,
                    "predicted_transition_sec": predicted_boundary,
                    "transition_abs_error_sec": abs(predicted_boundary - true_boundary),
                }
            )
        index["domains"][domain] = {"episode_count": len(episode_summaries), "episodes": episode_summaries}
        print(f"[{domain}] exported {len(episode_summaries)} held-out episodes", flush=True)
    (output / "index.json").write_text(json.dumps(index, indent=2) + "\n")
    print(f"Viewer data: {output}", flush=True)


if __name__ == "__main__":
    main()
