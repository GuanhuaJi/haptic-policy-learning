#!/usr/bin/env python3
"""Render a separate held-out gallery for fixed-0.5 first-crossing time error."""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from make_test_gallery import (
    MODEL_COLORS,
    extract_frame,
    force_to_video_offset,
    load_ensemble_predictions,
)
from train_compare import DEFAULT_HAPTIC, DEFAULT_NONHAPTIC


def first_crossing(time: np.ndarray, probability: np.ndarray, threshold: float) -> tuple[float | None, int | None]:
    indices = np.flatnonzero(np.asarray(probability) >= threshold)
    if not len(indices):
        return None, None
    index = int(indices[0])
    return float(time[index]), index


def render_panel(
    domain: str,
    key: str,
    item: dict,
    probabilities_by_size: dict[str, np.ndarray],
    seed: int,
    threshold: float,
    video_path: Path,
    video_offset: float,
    target: Path,
) -> dict:
    time = np.asarray(item["time"], dtype=np.float64)
    gt_time = float(item["split_time"])
    models = {}
    for size, probability in probabilities_by_size.items():
        probability = np.asarray(probability, dtype=np.float64)
        predicted_time, crossing_index = first_crossing(time, probability, threshold)
        signed_error = None if predicted_time is None else predicted_time - gt_time
        models[size] = {
            "probability": probability,
            "predicted_transition_sec": predicted_time,
            "crossing_index": crossing_index,
            "signed_error_sec": signed_error,
            "absolute_error_sec": None if signed_error is None else abs(signed_error),
        }

    frame_times = [gt_time - 1.0, gt_time, gt_time + 1.0]
    frames = [extract_frame(video_path, force_time + video_offset) for force_time in frame_times]
    fig = plt.figure(figsize=(13, 7.4), facecolor="white")
    grid = fig.add_gridspec(2, 3, height_ratios=[1.05, 0.82], hspace=0.31, wspace=0.04)

    frame_labels = ["1.0 s before", "GT transition", "1.0 s after"]
    for column, (frame, force_time, label) in enumerate(zip(frames, frame_times, frame_labels)):
        axis = fig.add_subplot(grid[0, column])
        axis.imshow(frame)
        axis.set_title(f"{label} · t={force_time:.2f} s", fontsize=10)
        for line_index, size in enumerate(probabilities_by_size):
            value = float(np.interp(force_time, time, models[size]["probability"]))
            axis.text(
                0.025,
                0.04 + line_index * 0.075,
                f"{size}  raw P(rotation)={value:.3f}",
                transform=axis.transAxes,
                color=MODEL_COLORS[size],
                fontsize=8,
                fontweight="bold",
                bbox={"facecolor": "white", "alpha": 0.78, "edgecolor": "none", "pad": 2},
            )
        axis.axis("off")

    probability_axis = fig.add_subplot(grid[1, :])
    probability_axis.axhline(
        threshold,
        color="#475569",
        linestyle="--",
        linewidth=1.3,
        label="Decision threshold",
        zorder=2,
    )
    for size, model in models.items():
        color = MODEL_COLORS[size]
        probability_axis.plot(
            time,
            model["probability"],
            color=color,
            linewidth=1.8,
            label=f"{size} P(rotation)",
            zorder=3,
        )
        predicted_time = model["predicted_transition_sec"]
        if predicted_time is not None:
            probability_axis.axvspan(
                min(predicted_time, gt_time),
                max(predicted_time, gt_time),
                color=color,
                alpha=0.07,
                zorder=0,
            )
            probability_axis.axvline(
                predicted_time,
                color=color,
                linestyle=":",
                linewidth=1.7,
                zorder=4,
            )
    probability_axis.axvline(
        gt_time,
        color="#16a34a",
        linestyle="--",
        linewidth=2.2,
        label="GT transition",
        zorder=5,
    )
    for frame_time in (frame_times[0], frame_times[2]):
        probability_axis.axvline(frame_time, color="#94a3b8", linestyle="--", linewidth=0.9, alpha=0.65)
    probability_axis.set_xlim(time[0], time[-1])
    probability_axis.set_ylim(-0.03, 1.03)
    probability_axis.set_ylabel("Rotation probability")
    probability_axis.set_xlabel("Force timeline (seconds)")
    probability_axis.set_title("Transition probability with 0.5 decision threshold", fontsize=9)
    probability_axis.grid(alpha=0.2)
    probability_axis.legend(loc="lower right", ncol=3, fontsize=7)

    fig.suptitle(
        f"{domain.capitalize()} held-out test · {key}\n"
        f"Fixed-threshold transition timing · seed={seed} · threshold={threshold:g} · GT={gt_time:.2f}s",
        fontsize=12,
    )
    fig.savefig(target, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return {
        "domain": domain,
        "episode": key,
        "seed": seed,
        "threshold": threshold,
        "image": target.name,
        "gt_transition_sec": gt_time,
        "models": {
            size: {
                key: value
                for key, value in model.items()
                if key not in {"probability", "crossing_index"}
            }
            for size, model in models.items()
        },
        "video_path": str(video_path),
        "video_offset_sec": video_offset,
        "frame_force_times_sec": frame_times,
    }


def gallery_html(records: list[dict], results: dict, model_sizes: list[str], seed: int, threshold: float) -> str:
    rows = []
    for domain in ("haptic", "nonhaptic"):
        domain_records = [record for record in records if record["domain"] == domain]
        for size in model_sizes:
            detected = [
                record["models"][size]["absolute_error_sec"]
                for record in domain_records
                if record["models"][size]["absolute_error_sec"] is not None
            ]
            displayed_mae = float(np.mean(detected)) if detected else float("nan")
            summary = results[domain]["force_models"][size]["summary"]["boundary_mae_sec"]
            rows.append(
                "<tr>"
                f"<td>{domain.capitalize()}</td><td>{size}</td>"
                f"<td>{displayed_mae:.2f} s</td><td>{len(detected)}/{len(domain_records)}</td>"
                f"<td>{summary['mean']:.2f} ± {summary['std']:.2f} s</td>"
                "</tr>"
            )

    sections = []
    for domain in ("haptic", "nonhaptic"):
        cards = []
        for record in (item for item in records if item["domain"] == domain):
            score_text = " · ".join(
                f"{size}: "
                + (
                    "no crossing"
                    if record["models"][size]["absolute_error_sec"] is None
                    else f"{record['models'][size]['absolute_error_sec']:.2f} s"
                )
                for size in model_sizes
            )
            cards.append(
                '<article class="card">'
                f'<a href="{html.escape(record["image"])}"><img loading="lazy" '
                f'src="{html.escape(record["image"])}" alt="{html.escape(record["episode"])} time error"></a>'
                f'<div><code>{html.escape(record["episode"])}</code>'
                f'<span>absolute time error · {score_text}</span></div>'
                "</article>"
            )
        sections.append(
            f'<h2>{domain.capitalize()} test episodes ({len(cards)})</h2>'
            f'<section class="grid">{"".join(cards)}</section>'
        )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Fixed-threshold Transition Time MAE Gallery</title>
<style>
:root {{ color-scheme:light; font-family:Inter,system-ui,sans-serif; background:#f5f7fb; color:#172033; }}
body {{ max-width:1500px; margin:0 auto; padding:28px; }}
.lead {{ max-width:1050px; color:#46536b; line-height:1.55; }}
table {{ border-collapse:collapse; background:white; margin:22px 0 34px; box-shadow:0 3px 14px #18233b12; }}
th,td {{ padding:10px 14px; border:1px solid #dce2ec; text-align:right; }}
th:first-child,td:first-child {{ text-align:left; }}
.grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(620px,1fr)); gap:18px; }}
.card {{ background:white; border-radius:10px; overflow:hidden; box-shadow:0 3px 14px #18233b18; }}
.card img {{ display:block; width:100%; height:auto; }}
.card div {{ display:flex; justify-content:space-between; gap:16px; padding:10px 14px 13px; font-size:13px; }}
.card span {{ white-space:nowrap; color:#526077; }}
@media (max-width:700px) {{ body {{ padding:14px; }} .grid {{ grid-template-columns:1fr; }} .card div {{ display:block; }} }}
</style>
</head>
<body>
<h1>Fixed-threshold Transition Time MAE</h1>
<p class="lead">This gallery is separate from the active-normalized accumulated-error gallery. Every image uses seed {seed}. Prediction is the first 10 Hz sample at which P(rotation) ≥ {threshold:g}. Signed error is prediction time minus GT time; its absolute value is each episode's contribution to MAE. The last table column is the mean ± sample SD across the five independently trained seeds.</p>
<p><a href="../transition_mae_by_capacity.png">Five-seed capacity summary</a> · <a href="../test_gallery/index.html">Accumulated-error gallery</a> · <a href="gallery.json">Gallery metadata</a></p>
<table><thead><tr><th>Domain</th><th>Model</th><th>Displayed seed {seed} MAE</th><th>Crossings</th><th>Five-seed MAE</th></tr></thead><tbody>{''.join(rows)}</tbody></table>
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
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--sample-hz", type=float, default=10.0)
    parser.add_argument("--history", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--max-episodes", type=int)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    if not 0.0 <= args.threshold <= 1.0:
        raise ValueError("threshold must be in [0, 1]")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device(
        "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    )
    results_root = args.results_root.resolve()
    output = args.output.resolve() if args.output else results_root / "time_mae_gallery"
    output.mkdir(parents=True, exist_ok=True)
    results = json.loads((results_root / "results.json").read_text())
    records = []

    for domain, dataset_root in (("haptic", args.haptic_root), ("nonhaptic", args.nonhaptic_root)):
        bundles = {}
        entries = None
        for size in args.model_sizes:
            print(f"[{domain}] loading {size} seed={args.seed}", flush=True)
            predictions, _, size_entries = load_ensemble_predictions(
                domain,
                dataset_root,
                results_root,
                size,
                [args.seed],
                args.sample_hz,
                args.history,
                args.batch_size,
                device,
                args.threshold,
            )
            if entries is not None and entries.keys() != size_entries.keys():
                raise ValueError("Model capacities do not share the same test episodes")
            entries = size_entries
            bundles[size] = predictions[0]
        assert entries is not None
        keys = sorted(entries)
        if args.max_episodes is not None:
            keys = keys[: args.max_episodes]
        for index, key in enumerate(keys, 1):
            source_item = entries[key]
            episode_dir = dataset_root / source_item["raw_episode_path"]
            probabilities = {size: bundles[size][key]["probability"] for size in args.model_sizes}
            filename = f"{domain}_{key.replace('/', '_')}.jpg"
            records.append(
                render_panel(
                    domain,
                    key,
                    bundles[args.model_sizes[0]][key],
                    probabilities,
                    args.seed,
                    args.threshold,
                    episode_dir / "external.mp4",
                    force_to_video_offset(episode_dir),
                    output / filename,
                )
            )
            print(f"[{domain}] rendered {index}/{len(keys)} {key}", flush=True)

    (output / "gallery.json").write_text(json.dumps(records, indent=2) + "\n")
    (output / "index.html").write_text(
        gallery_html(records, results, args.model_sizes, args.seed, args.threshold)
    )
    print(f"Gallery: {output / 'index.html'}", flush=True)


if __name__ == "__main__":
    main()
