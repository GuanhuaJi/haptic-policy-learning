#!/usr/bin/env python3
"""Create test-result MP4s with video above and causal model probabilities below."""

from __future__ import annotations

import argparse
import html
import json
import math
import subprocess
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from make_test_gallery import MODEL_COLORS, force_to_video_offset, load_ensemble_predictions
from train_compare import DEFAULT_HAPTIC, DEFAULT_NONHAPTIC, boundary_from_probability


VIDEO_WIDTH = 480
VIDEO_HEIGHT = 270
GRAPH_HEIGHT = 180
BACKGROUND = "#0f1928"
GRID = "#2c3c54"
TEXT = "#e7eef9"
MUTED = "#92a4bd"
REVIEWED = "#35d077"
CURRENT = "#ffd166"


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    path = Path("/usr/share/fonts/truetype/dejavu") / name
    if path.is_file():
        return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


FONT_SMALL = font(10)
FONT_LABEL = font(11)
FONT_BOLD = font(11, bold=True)


def probe_duration(video_path: Path) -> float:
    completed = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(video_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    duration = float(completed.stdout.strip())
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError(f"Invalid video duration for {video_path}: {duration}")
    return duration


def draw_dashed_vertical(draw: ImageDraw.ImageDraw, x: int, top: int, bottom: int, color: str, width: int = 1) -> None:
    position = top
    while position < bottom:
        draw.line((x, position, x, min(position + 5, bottom)), fill=color, width=width)
        position += 9


def graph_frame(
    force_time: float,
    timeline: np.ndarray,
    models: dict[str, dict],
    reviewed_transition: float,
) -> Image.Image:
    image = Image.new("RGB", (VIDEO_WIDTH, GRAPH_HEIGHT), BACKGROUND)
    draw = ImageDraw.Draw(image)
    margin_left, margin_right, margin_top, margin_bottom = 38, 10, 34, 24
    plot_width = VIDEO_WIDTH - margin_left - margin_right
    plot_height = GRAPH_HEIGHT - margin_top - margin_bottom
    start, end = float(timeline[0]), float(timeline[-1])

    def x(value: float) -> int:
        return round(margin_left + (value - start) / (end - start) * plot_width)

    def y(value: float) -> int:
        return round(margin_top + (1 - value) * plot_height)

    for value in (0.0, 0.5, 1.0):
        py = y(value)
        draw.line((margin_left, py, VIDEO_WIDTH - margin_right, py), fill=GRID, width=1)
        draw.text((margin_left - 5, py), f"{value:.1f}", font=FONT_SMALL, fill=MUTED, anchor="rm")
    for fraction in (0.0, 0.25, 0.5, 0.75, 1.0):
        value = start + fraction * (end - start)
        px = x(value)
        draw.text((px, GRAPH_HEIGHT - 5), f"{value:.0f}s", font=FONT_SMALL, fill=MUTED, anchor="mb")

    draw_dashed_vertical(draw, x(reviewed_transition), margin_top, margin_top + plot_height, REVIEWED, 2)
    for size, model in models.items():
        draw_dashed_vertical(
            draw,
            x(model["predicted_transition_sec"]),
            margin_top,
            margin_top + plot_height,
            model["color"],
            1,
        )

    current_index = int(np.searchsorted(timeline, force_time, side="right") - 1)
    if current_index >= 0:
        current_index = min(current_index, len(timeline) - 1)
        for size, model in models.items():
            points = [(x(float(timeline[index])), y(float(model["probability"][index]))) for index in range(current_index + 1)]
            if len(points) > 1:
                draw.line(points, fill=model["color"], width=2, joint="curve")
        if start <= force_time <= end:
            draw.line((x(force_time), margin_top, x(force_time), margin_top + plot_height), fill=CURRENT, width=1)

    draw.text((8, 7), f"force t={force_time:5.2f}s", font=FONT_BOLD, fill=TEXT)
    text_x = 112
    for size in ("10k", "50k", "100k"):
        model = models[size]
        probability = (
            f"{float(np.interp(force_time, timeline, model['probability'])):.3f}"
            if force_time >= start
            else "n/a"
        )
        draw.text((text_x, 7), f"{size} P(rot)={probability}", font=FONT_BOLD, fill=model["color"])
        text_x += 120
    draw.text((8, 21), "green=GT · dotted=first P≥0.5 · yellow=now", font=FONT_SMALL, fill=MUTED)
    return image


def render_result_video(
    domain: str,
    key: str,
    item: dict,
    probabilities_by_size: dict[str, list[np.ndarray]],
    thresholds: dict[str, float],
    video_path: Path,
    video_offset: float,
    target: Path,
    fps: float,
) -> dict:
    timeline = np.asarray(item["time"], dtype=np.float64)
    reviewed_transition = float(item["split_time"])
    models = {}
    for size, probabilities in probabilities_by_size.items():
        mean = np.stack(probabilities).mean(axis=0)
        predicted = boundary_from_probability(timeline, mean, thresholds[size])
        models[size] = {
            "probability": mean,
            "predicted_transition_sec": predicted,
            "transition_error_sec": predicted - reviewed_transition,
            "color": MODEL_COLORS[size],
        }
    duration = probe_duration(video_path)
    frame_count = max(1, math.ceil(duration * fps))
    target.parent.mkdir(parents=True, exist_ok=True)
    filter_graph = (
        f"[0:v]fps={fps:g},scale={VIDEO_WIDTH}:{VIDEO_HEIGHT}:force_original_aspect_ratio=decrease,"
        f"pad={VIDEO_WIDTH}:{VIDEO_HEIGHT}:(ow-iw)/2:(oh-ih)/2:black[top];"
        f"[top][1:v]vstack=inputs=2[out]"
    )
    command = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s:v",
        f"{VIDEO_WIDTH}x{GRAPH_HEIGHT}",
        "-r",
        f"{fps:g}",
        "-i",
        "pipe:0",
        "-filter_complex",
        filter_graph,
        "-map",
        "[out]",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "27",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-shortest",
        str(target),
    ]
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert process.stdin is not None
    try:
        for frame_index in range(frame_count):
            video_time = frame_index / fps
            force_time = video_time - video_offset
            process.stdin.write(graph_frame(force_time, timeline, models, reviewed_transition).tobytes())
        process.stdin.close()
        stderr = process.stderr.read().decode(errors="replace") if process.stderr is not None else ""
        return_code = process.wait()
    except Exception:
        process.kill()
        process.wait()
        target.unlink(missing_ok=True)
        raise
    if return_code != 0 or not target.is_file():
        target.unlink(missing_ok=True)
        raise RuntimeError(f"FFmpeg failed for {key}: {stderr.strip()}")
    return {
        "domain": domain,
        "episode": key,
        "video": target.name,
        "duration_sec": duration,
        "fps": fps,
        "frame_count": frame_count,
        "reviewed_transition_sec": reviewed_transition,
        "models": {
            size: {
                "predicted_transition_sec": model["predicted_transition_sec"],
                "transition_error_sec": model["transition_error_sec"],
            }
            for size, model in models.items()
        },
    }


def video_gallery(records: list[dict]) -> str:
    sections = []
    for domain in ("haptic", "nonhaptic"):
        cards = []
        for record in (item for item in records if item["domain"] == domain):
            cards.append(
                '<article class="card">'
                f'<video controls preload="metadata" src="{html.escape(record["video"])}"></video>'
                f'<code>{html.escape(record["episode"])}</code>'
                "</article>"
            )
        sections.append(f"<h2>{domain.capitalize()} test MP4s ({len(cards)})</h2><section>{''.join(cards)}</section>")
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Held-out Transition Detector MP4s</title><style>
body{{font-family:system-ui,sans-serif;background:#0b1422;color:#edf4ff;margin:0 auto;padding:24px;max-width:1500px}}
p{{color:#9dafc8}}section{{display:grid;grid-template-columns:repeat(auto-fit,minmax(430px,1fr));gap:18px}}
.card{{background:#152238;border:1px solid #2b3d58;border-radius:9px;overflow:hidden}}video{{display:block;width:100%;height:auto;background:black}}code{{display:block;padding:9px 12px;color:#cfe4ff}}
</style></head><body><h1>Held-out Transition Detector MP4s</h1>
<p>All test-only episodes. Upper: external-camera video. Lower: causal 10k/50k/100k five-seed mean P(rotation), revealed in realtime. The predicted transition is the first P(rotation) ≥ 0.5 sample.</p>
{''.join(sections)}</body></html>"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--haptic-root", type=Path, default=DEFAULT_HAPTIC)
    parser.add_argument("--nonhaptic-root", type=Path, default=DEFAULT_NONHAPTIC)
    parser.add_argument("--results-root", type=Path, default=Path(__file__).resolve().parent / "results")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--model-sizes", nargs="+", default=["10k", "50k", "100k"], choices=["10k", "50k", "100k"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33, 44, 55])
    parser.add_argument("--sample-hz", type=float, default=10.0)
    parser.add_argument("--history", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--max-episodes", type=int, help="limit episodes per domain for a smoke test")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    if set(args.model_sizes) != {"10k", "50k", "100k"}:
        raise ValueError("Result MP4s require all three model sizes: 10k, 50k, and 100k")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    results_root = args.results_root.resolve()
    output = args.output.resolve() if args.output else results_root / "test_videos"
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for domain, dataset_root in (("haptic", args.haptic_root), ("nonhaptic", args.nonhaptic_root)):
        bundles = {}
        entries = None
        for size in args.model_sizes:
            print(f"[{domain}] loading {size} ensemble", flush=True)
            predictions, thresholds, size_entries = load_ensemble_predictions(
                domain, dataset_root, results_root, size, args.seeds, args.sample_hz,
                args.history, args.batch_size, device,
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
            source = entries[key]
            episode_dir = dataset_root / source["raw_episode_path"]
            probabilities = {
                size: [prediction[key]["probability"] for prediction in bundle["predictions"]]
                for size, bundle in bundles.items()
            }
            filename = f"{domain}_{key.replace('/', '_')}.mp4"
            record = render_result_video(
                domain,
                key,
                bundles["10k"]["predictions"][0][key],
                probabilities,
                {size: bundle["threshold"] for size, bundle in bundles.items()},
                episode_dir / "external.mp4",
                force_to_video_offset(episode_dir),
                output / filename,
                args.fps,
            )
            records.append(record)
            print(f"[{domain}] rendered MP4 {index}/{len(keys)} {key}", flush=True)
    (output / "videos.json").write_text(json.dumps(records, indent=2) + "\n")
    (output / "index.html").write_text(video_gallery(records))
    print(f"MP4 gallery: {output / 'index.html'}", flush=True)


if __name__ == "__main__":
    main()
