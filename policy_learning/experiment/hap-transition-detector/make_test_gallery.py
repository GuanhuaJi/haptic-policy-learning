#!/usr/bin/env python3
"""Render held-out video frames and model-head probabilities in synchronized panels."""

from __future__ import annotations

import argparse
import csv
import html
import json
import subprocess
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from evaluate_accumulated_probability import accumulate_probability
from train_compare import (
    DEFAULT_HAPTIC,
    DEFAULT_NONHAPTIC,
    TinyCausalMLP,
    boundary_from_probability,
    load_episodes,
    predict_model,
)


MODEL_COLORS = {"10k": "#2563eb", "50k": "#7c3aed", "100k": "#db2777"}


def accumulate_on_active_segment(
    probability: np.ndarray,
    time: np.ndarray,
    start_sec: float,
    end_sec: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Reset accumulation at force onset and hold its final value after release."""
    probability = np.asarray(probability, dtype=np.float64)
    active_mask = (time >= start_sec) & (time <= end_sec)
    if active_mask.sum() < 2:
        raise ValueError("Too few prediction samples inside force-active segment")
    accumulated = np.zeros_like(probability)
    accumulated[active_mask] = accumulate_probability(probability[active_mask])
    accumulated[time > end_sec] = accumulated[active_mask][-1]
    return accumulated, active_mask


def first_integer(path: Path, column: str) -> int:
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            try:
                return int(row[column])
            except (KeyError, TypeError, ValueError):
                continue
    raise ValueError(f"No valid {column} in {path}")


def force_to_video_offset(episode_dir: Path) -> float:
    force_start = first_integer(episode_dir / "robot_control.csv", "t_perf_ns")
    video_start = first_integer(episode_dir / "external_frames.csv", "t_capture_perf_ns")
    return (force_start - video_start) / 1_000_000_000


def extract_frame(video_path: Path, video_time: float) -> np.ndarray:
    with tempfile.TemporaryDirectory(prefix="transition-frame-") as temporary:
        target = Path(temporary) / "frame.jpg"
        command = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            f"{max(0.0, video_time):.6f}",
            "-i",
            str(video_path),
            "-frames:v",
            "1",
            "-vf",
            "scale=480:-2",
            "-q:v",
            "2",
            str(target),
        ]
        completed = subprocess.run(command, capture_output=True, text=True)
        if completed.returncode != 0 or not target.is_file():
            raise RuntimeError(f"FFmpeg failed for {video_path}: {completed.stderr.strip()}")
        return plt.imread(target)


def load_ensemble_predictions(
    domain: str,
    dataset_root: Path,
    results_root: Path,
    model_size: str,
    seeds: list[int],
    sample_hz: float,
    history: int,
    batch_size: int,
    device: torch.device,
    decision_threshold: float = 0.5,
):
    episodes, manifest = load_episodes(dataset_root, sample_hz, history)
    by_seed = []
    thresholds = []
    for seed in seeds:
        checkpoint_path = results_root / f"{domain}_{model_size}_seed{seed}.pt"
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        metadata = checkpoint["metadata"]
        model = TinyCausalMLP(history, tuple(metadata["hidden_dims"])).to(device)
        model.load_state_dict(checkpoint["model_state_dict"])
        predictions = predict_model(
            model,
            episodes,
            "test",
            history,
            np.asarray(checkpoint["feature_mean"], dtype=np.float32),
            np.asarray(checkpoint["feature_std"], dtype=np.float32),
            device,
            batch_size,
        )
        by_seed.append(predictions)
        thresholds.append(float(decision_threshold))
    entries = {
        f"{item['batch_id']}/{item['episode_id']}": item
        for item in manifest["episodes"]
        if item["split"] == "test"
    }
    return by_seed, thresholds, entries


def render_panel(
    domain: str,
    key: str,
    item: dict,
    probabilities_by_size: dict[str, np.ndarray],
    thresholds: dict[str, float],
    segment: dict,
    display_seed: int,
    video_path: Path,
    video_offset: float,
    target: Path,
) -> dict:
    time = np.asarray(item["time"])
    true_boundary = float(item["split_time"])
    active_start = float(segment["start_sec"])
    active_end = float(segment["end_sec"])
    active_mask = (time >= active_start) & (time <= active_end)
    active_time = time[active_mask]
    active_duration = active_end - active_start
    normalized_time = (active_time - active_start) / active_duration
    normalized_gt = (true_boundary - active_start) / active_duration
    gt = np.asarray(item["label"], dtype=np.float64)
    models = {}
    for size, probability in probabilities_by_size.items():
        probability = np.asarray(probability, dtype=np.float64)
        accumulated, _ = accumulate_on_active_segment(probability, time, active_start, active_end)
        normalized_crps = float(np.mean((accumulated[active_mask] - gt[active_mask]) ** 2))
        predicted = boundary_from_probability(time, probability, thresholds[size])
        models[size] = {
            "probability": probability,
            "accumulated": accumulated,
            "threshold": thresholds[size],
            "predicted_transition_sec": predicted,
            "transition_error_sec": predicted - true_boundary,
            "active_normalized_crps": normalized_crps,
        }
    frame_force_times = [true_boundary - 1.0, true_boundary, true_boundary + 1.0]
    frames = [extract_frame(video_path, value + video_offset) for value in frame_force_times]

    fig = plt.figure(figsize=(13, 10), facecolor="white")
    grid = fig.add_gridspec(3, 3, height_ratios=[1.05, 0.72, 0.72], hspace=0.26, wspace=0.04)
    labels = ["1.0 s before", "GT transition", "1.0 s after"]
    for index, (frame, force_time, label) in enumerate(zip(frames, frame_force_times, labels)):
        axis = fig.add_subplot(grid[0, index])
        axis.imshow(frame)
        axis.set_title(f"{label} · t={force_time:.2f} s", fontsize=10)
        for line_index, size in enumerate(probabilities_by_size):
            probability = np.interp(force_time, time, models[size]["probability"])
            accumulated = np.interp(force_time, time, models[size]["accumulated"])
            axis.text(
                0.025,
                0.04 + line_index * 0.075,
                f"{size}  raw={probability:.3f} · accumulated={accumulated:.3f}",
                transform=axis.transAxes,
                color=MODEL_COLORS[size],
                fontsize=8,
                fontweight="bold",
                bbox={"facecolor": "white", "alpha": 0.78, "edgecolor": "none", "pad": 2},
            )
        axis.axis("off")

    raw_axis = fig.add_subplot(grid[1, :])
    for size, model in models.items():
        color = MODEL_COLORS[size]
        raw_axis.plot(
            normalized_time,
            model["probability"][active_mask],
            color=color,
            linewidth=1.8,
            label=f"{size} param",
        )
    raw_axis.axvline(
        normalized_gt,
        color="#16a34a",
        linestyle="--",
        linewidth=2,
        label="GT transition",
    )
    raw_axis.axvline(0.0, color="#0284c7", linestyle="-.", linewidth=1.3)
    raw_axis.axvline(1.0, color="#dc2626", linestyle="-.", linewidth=1.3)
    raw_axis.set_xlim(0.0, 1.0)
    raw_axis.set_ylim(-0.03, 1.03)
    raw_axis.set_ylabel("Rotation probability")
    raw_axis.set_title("Rotation probability", fontsize=9)
    raw_axis.grid(alpha=0.2)
    raw_axis.legend(loc="lower right", ncol=1, fontsize=8)
    raw_axis.tick_params(axis="x", labelbottom=False)

    accumulated_axis = fig.add_subplot(grid[2, :], sharex=raw_axis)
    for size, model in models.items():
        color = MODEL_COLORS[size]
        accumulated_axis.fill_between(
            normalized_time,
            model["accumulated"][active_mask],
            gt[active_mask],
            color=color,
            alpha=0.075,
            interpolate=True,
            zorder=1,
        )
        accumulated_axis.plot(
            normalized_time,
            model["accumulated"][active_mask],
            color=color,
            linewidth=1.8,
            zorder=3,
            label=f"{size} param",
        )
    accumulated_axis.step(
        normalized_time,
        gt[active_mask],
        where="post",
        color="#111827",
        linewidth=1.4,
        alpha=0.8,
    )
    accumulated_axis.axvline(
        normalized_gt,
        color="#16a34a",
        linestyle="--",
        linewidth=2,
        label="GT transition",
    )
    accumulated_axis.axvline(0.0, color="#0284c7", linestyle="-.", linewidth=1.3)
    accumulated_axis.axvline(1.0, color="#dc2626", linestyle="-.", linewidth=1.3)
    accumulated_axis.set_xlim(0.0, 1.0)
    accumulated_axis.set_ylim(-0.03, 1.03)
    accumulated_axis.set_xlabel("Normalized time")
    accumulated_axis.set_ylabel("Accumulated\nprobability")
    accumulated_axis.set_title("Accumulated probability", fontsize=9, pad=4)
    accumulated_axis.grid(alpha=0.2)
    accumulated_axis.legend(loc="lower right", ncol=1, fontsize=8)
    fig.suptitle(
        f"{domain.capitalize()} held-out test · {key}\n"
        f"Force-active normalized timeline · seed={display_seed} · GT position={normalized_gt:.3f}",
        fontsize=12,
    )
    fig.savefig(target, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return {
        "domain": domain,
        "episode": key,
        "seed": display_seed,
        "image": target.name,
        "reviewed_transition_sec": true_boundary,
        "force_active_start_sec": active_start,
        "force_active_end_sec": active_end,
        "models": {
            size: {
                "threshold": model["threshold"],
                "predicted_transition_sec": model["predicted_transition_sec"],
                "transition_error_sec": model["transition_error_sec"],
                "transition_abs_error_sec": abs(model["transition_error_sec"]),
                "active_normalized_crps": model["active_normalized_crps"],
            }
            for size, model in models.items()
        },
        "video_path": str(video_path),
        "video_offset_sec": video_offset,
        "frame_force_times_sec": frame_force_times,
    }


def gallery_html(
    records: list[dict],
    results: dict,
    active_results: dict,
    model_sizes: list[str],
    display_seed: int,
    summary_seeds: list[int],
) -> str:
    rows = []
    for domain in ("haptic", "nonhaptic"):
        for size in model_sizes:
            model = results[domain]["force_models"][size]
            metrics = active_results[domain][size]["summary"]
            rows.append(
                "<tr>"
                f"<td>{domain.capitalize()}</td><td>{size}</td><td>{model['parameter_count']:,}</td>"
                f"<td>{metrics['active_normalized_crps']['mean']:.3f} ± "
                f"{metrics['active_normalized_crps']['std']:.3f}</td>"
                f"<td>{metrics['active_normalized_l1']['mean']:.3f} ± "
                f"{metrics['active_normalized_l1']['std']:.3f}</td>"
                f"<td>{metrics['active_crps_sec']['mean']:.2f} ± "
                f"{metrics['active_crps_sec']['std']:.2f} s</td>"
                "</tr>"
            )
    sections = []
    for domain in ("haptic", "nonhaptic"):
        cards = []
        domain_records = [record for record in records if record["domain"] == domain]
        for record in domain_records:
            score_text = " · ".join(
                f"{size}: {record['models'][size]['active_normalized_crps']:.3f}"
                for size in model_sizes
            )
            cards.append(
                '<article class="card">'
                f'<a href="{html.escape(record["image"])}"><img loading="lazy" src="{html.escape(record["image"])}" '
                f'alt="{html.escape(record["episode"])} video frames and model probability"></a>'
                f'<div><code>{html.escape(record["episode"])}</code>'
                f'<span>active nCRPS · {score_text}</span></div>'
                "</article>"
            )
        sections.append(f"<h2>{domain.capitalize()} test episodes ({len(cards)})</h2><section class=\"grid\">{''.join(cards)}</section>")
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Haptic vs Nonhaptic Transition Detector Test Gallery</title>
<style>
:root {{ color-scheme: light; font-family: Inter, system-ui, sans-serif; background:#f5f7fb; color:#172033; }}
body {{ max-width:1500px; margin:0 auto; padding:28px; }}
h1 {{ margin-bottom:8px; }} .lead {{ max-width:1000px; color:#46536b; line-height:1.55; }}
table {{ border-collapse:collapse; background:white; margin:22px 0 34px; box-shadow:0 3px 14px #18233b12; }}
th,td {{ padding:10px 14px; border:1px solid #dce2ec; text-align:right; }} th:first-child,td:first-child {{ text-align:left; }}
.grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(620px,1fr)); gap:18px; }}
.card {{ background:white; border-radius:10px; overflow:hidden; box-shadow:0 3px 14px #18233b18; }}
.card img {{ display:block; width:100%; height:auto; }}
.card div {{ display:flex; justify-content:space-between; gap:16px; padding:10px 14px 13px; font-size:13px; }}
.card span {{ white-space:nowrap; color:#526077; }}
@media (max-width:700px) {{ body {{ padding:14px; }} .grid {{ grid-template-columns:1fr; }} .card div {{ display:block; }} table {{ font-size:12px; }} }}
</style>
</head>
<body>
<h1>Haptic vs Nonhaptic Transition Detector</h1>
<p class="lead">All 40 held-out test episodes from the fixed 8:1:1 split. Every image shows one independently trained checkpoint only: seed {display_seed}. Raw and accumulated trajectories are cropped to the GT-blind force-active segment and mapped to normalized time, with force onset at 0 and release at 1. Accumulation is reset to zero at onset and uses C_t = C_(t-1) + (1-C_(t-1))P_t through release. Both plots use the same vertically stacked 10k param, 50k param, and 100k param legend. The summary table remains the mean ± sample SD across seeds {html.escape(str(summary_seeds))}.</p>
<p><a href="../active_normalized_crps_by_capacity.png">Active-normalized CRPS summary</a> · <a href="../ACTIVE_SEGMENT_CRPS.md">Metric definition and report</a> · <a href="gallery.json">Gallery metadata</a></p>
<table><thead><tr><th>Domain</th><th>Model</th><th>Parameters</th><th>Active-normalized CRPS</th><th>Active-normalized L1</th><th>Active CRPS</th></tr></thead><tbody>{''.join(rows)}</tbody></table>
{''.join(sections)}
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--haptic-root", type=Path, default=DEFAULT_HAPTIC)
    parser.add_argument("--nonhaptic-root", type=Path, default=DEFAULT_NONHAPTIC)
    parser.add_argument("--results-root", type=Path, default=Path(__file__).resolve().parent / "results")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--model-sizes", nargs="+", default=["10k", "50k", "100k"], choices=["10k", "50k", "100k"])
    parser.add_argument("--seed", type=int, default=11, help="single checkpoint seed drawn in every episode image")
    parser.add_argument("--sample-hz", type=float, default=10.0)
    parser.add_argument("--history", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--max-episodes", type=int, help="limit episodes per domain for a smoke test")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    results_root = args.results_root.resolve()
    output = args.output.resolve() if args.output else results_root / "test_gallery"
    output.mkdir(parents=True, exist_ok=True)
    results = json.loads((results_root / "results.json").read_text())
    active_results = json.loads((results_root / "active_segment_crps_results.json").read_text())
    records = []
    for domain, dataset_root in (("haptic", args.haptic_root), ("nonhaptic", args.nonhaptic_root)):
        bundles = {}
        entries = None
        for size in args.model_sizes:
            print(f"[{domain}] loading {size} seed={args.seed}", flush=True)
            predictions, thresholds, size_entries = load_ensemble_predictions(
                domain,
                dataset_root,
                results_root,
                size,
                [args.seed],
                args.sample_hz,
                args.history,
                args.batch_size,
                device,
            )
            if entries is not None and entries.keys() != size_entries.keys():
                raise ValueError("Model capacities do not share the same test episodes")
            entries = size_entries
            bundles[size] = {"predictions": predictions, "threshold": float(np.mean(thresholds))}
        assert entries is not None
        keys = sorted(entries)
        if args.max_episodes is not None:
            keys = keys[: args.max_episodes]
        for index, key in enumerate(keys, 1):
            source_item = entries[key]
            episode_dir = dataset_root / source_item["raw_episode_path"]
            probabilities_by_size = {
                size: bundle["predictions"][0][key]["probability"]
                for size, bundle in bundles.items()
            }
            panel_item = bundles[args.model_sizes[0]]["predictions"][0][key]
            filename = f"{domain}_{key.replace('/', '_')}.jpg"
            record = render_panel(
                domain,
                key,
                panel_item,
                probabilities_by_size,
                {size: bundle["threshold"] for size, bundle in bundles.items()},
                active_results[domain]["force_segments"][key],
                args.seed,
                episode_dir / "external.mp4",
                force_to_video_offset(episode_dir),
                output / filename,
            )
            records.append(record)
            print(f"[{domain}] rendered {index}/{len(keys)} {key}", flush=True)
    (output / "gallery.json").write_text(json.dumps(records, indent=2) + "\n")
    (output / "index.html").write_text(
        gallery_html(
            records,
            results,
            active_results,
            args.model_sizes,
            args.seed,
            active_results["protocol"]["seeds"],
        )
    )
    print(f"Gallery: {output / 'index.html'}", flush=True)


if __name__ == "__main__":
    main()
