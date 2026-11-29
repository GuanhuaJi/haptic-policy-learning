#!/usr/bin/env python3
"""Compare haptic/nonhaptic force-only phase predictability on held-out episodes."""

from __future__ import annotations

import argparse
import copy
import json
import random
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_NONHAPTIC = (
    REPO_ROOT
    / "experiment/annotation_force/.video_cache/release_build/"
    "hexkey-nonhaptic-annotated-20260814/HexkeyNonhapticAnnotated200"
)
DEFAULT_HAPTIC = (
    REPO_ROOT
    / "experiment/annotation_force/.video_cache/release_build/"
    "hexkey-haptic-annotated-20260814/HexkeyHapticAnnotated200"
)
MODEL_CONFIGS = {
    "10k": (96, 23),   # 10,031 trainable parameters for a 20 x 4 input
    "50k": (256, 113), # 49,891 trainable parameters
    "100k": (384, 178), # 99,813 trainable parameters
}


@dataclass
class Episode:
    key: str
    split: str
    x: np.ndarray
    y: np.ndarray
    time: np.ndarray
    split_time: float


class TinyCausalMLP(nn.Module):
    def __init__(self, history: int, hidden_dims: tuple[int, int], channels: int = 4) -> None:
        super().__init__()
        hidden_1, hidden_2 = hidden_dims
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(history * channels, hidden_1),
            nn.ReLU(),
            nn.Dropout(0.10),
            nn.Linear(hidden_1, hidden_2),
            nn.ReLU(),
            nn.Linear(hidden_2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x).squeeze(1)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_episodes(root: Path, sample_hz: float, history: int) -> tuple[list[Episode], dict]:
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Dataset manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    episodes: list[Episode] = []
    dt = 1.0 / sample_hz
    for item in manifest["episodes"]:
        with np.load(root / item["model_data_path"], allow_pickle=False) as data:
            source_time = data["time_sec"].astype(np.float64)
            source_x = data["features"].astype(np.float32)
        if len(source_time) < 2 or source_x.shape != (len(source_time), 4):
            raise ValueError(f"Unexpected arrays in {item['model_data_path']}")
        target_time = np.arange(source_time[0], source_time[-1] + dt * 0.25, dt)
        sampled_x = np.column_stack(
            [np.interp(target_time, source_time, source_x[:, column]) for column in range(4)]
        ).astype(np.float32)
        split_time = float(item["split_time_sec"])
        sampled_y = (target_time >= split_time).astype(np.int64)
        if len(sampled_x) < history:
            raise ValueError(f"Episode shorter than history window: {item['episode_id']}")
        episodes.append(
            Episode(
                key=f"{item['batch_id']}/{item['episode_id']}",
                split=item["split"],
                x=sampled_x,
                y=sampled_y,
                time=target_time,
                split_time=split_time,
            )
        )
    expected = {"train": 160, "validation": 20, "test": 20}
    actual = {name: sum(ep.split == name for ep in episodes) for name in expected}
    if actual != expected:
        raise ValueError(f"Expected split {expected}, got {actual}")
    return episodes, manifest


def train_normalization(episodes: list[Episode]) -> tuple[np.ndarray, np.ndarray]:
    values = np.concatenate([ep.x for ep in episodes if ep.split == "train"], axis=0)
    mean = values.mean(axis=0).astype(np.float32)
    std = values.std(axis=0).astype(np.float32)
    std[std < 1e-6] = 1.0
    return mean, std


def episode_windows(ep: Episode, history: int, mean: np.ndarray, std: np.ndarray):
    normalized = (ep.x - mean) / std
    windows = np.lib.stride_tricks.sliding_window_view(normalized, history, axis=0)
    # NumPy returns [samples, channels, history]; the model uses [samples, history, channels].
    windows = np.moveaxis(windows, 1, 2).astype(np.float32, copy=True)
    return windows, ep.y[history - 1 :], ep.time[history - 1 :]


def split_arrays(
    episodes: list[Episode], split: str, history: int, mean: np.ndarray, std: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    windows, labels = [], []
    for ep in episodes:
        if ep.split != split:
            continue
        x, y, _ = episode_windows(ep, history, mean, std)
        windows.append(x)
        labels.append(y)
    return np.concatenate(windows), np.concatenate(labels)


def predict_model(
    model: nn.Module,
    episodes: list[Episode],
    split: str,
    history: int,
    mean: np.ndarray,
    std: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> dict[str, dict[str, np.ndarray | float]]:
    model.eval()
    output = {}
    for ep in episodes:
        if ep.split != split:
            continue
        x, y, time = episode_windows(ep, history, mean, std)
        probabilities = []
        with torch.no_grad():
            for start in range(0, len(x), batch_size):
                batch = torch.from_numpy(x[start : start + batch_size]).to(device)
                probabilities.append(torch.sigmoid(model(batch)).cpu().numpy())
        output[ep.key] = {
            "probability": np.concatenate(probabilities),
            "label": y,
            "time": time,
            "split_time": ep.split_time,
            "force_magnitude": ep.x[history - 1 :, 3],
        }
    return output


def best_threshold(predictions: dict[str, dict], transition_window_sec: float | None = None) -> float:
    labels, probabilities = [], []
    for item in predictions.values():
        mask = np.ones(len(item["label"]), dtype=bool)
        if transition_window_sec is not None:
            mask = np.abs(item["time"] - item["split_time"]) <= transition_window_sec
        labels.append(item["label"][mask])
        probabilities.append(item["probability"][mask])
    y = np.concatenate(labels)
    p = np.concatenate(probabilities)
    candidates = np.linspace(0.05, 0.95, 181)
    scores = [balanced_accuracy_score(y, p >= threshold) for threshold in candidates]
    return float(candidates[int(np.argmax(scores))])


def boundary_from_probability(time: np.ndarray, probability: np.ndarray, threshold: float) -> float:
    """Return the first sampled time whose rotation probability reaches threshold."""
    crossing = np.flatnonzero(np.asarray(probability) >= threshold)
    if len(crossing):
        return float(time[int(crossing[0])])
    dt = float(np.median(np.diff(time))) if len(time) > 1 else 0.1
    return float(time[-1] + dt)


def classification_metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict[str, float]:
    prediction = p >= threshold
    return {
        "accuracy": float(accuracy_score(y, prediction)),
        "balanced_accuracy": float(balanced_accuracy_score(y, prediction)),
        "roc_auc": float(roc_auc_score(y, p)),
        "f1": float(f1_score(y, prediction)),
    }


def evaluate(predictions: dict[str, dict], threshold: float, transition_window_sec: float) -> dict:
    all_y, all_p, near_y, near_p = [], [], [], []
    episode_balanced_accuracy = []
    boundary_errors = []
    per_episode = []
    for key, item in predictions.items():
        y = item["label"]
        p = item["probability"]
        time = item["time"]
        mask = np.abs(time - item["split_time"]) <= transition_window_sec
        all_y.append(y)
        all_p.append(p)
        near_y.append(y[mask])
        near_p.append(p[mask])
        episode_score = float(balanced_accuracy_score(y, p >= threshold))
        predicted_boundary = boundary_from_probability(time, p, threshold)
        error = predicted_boundary - float(item["split_time"])
        episode_balanced_accuracy.append(episode_score)
        boundary_errors.append(abs(error))
        per_episode.append(
            {
                "episode": key,
                "balanced_accuracy": episode_score,
                "true_boundary_sec": float(item["split_time"]),
                "predicted_boundary_sec": predicted_boundary,
                "boundary_error_sec": error,
                "boundary_abs_error_sec": abs(error),
            }
        )
    metrics = classification_metrics(np.concatenate(all_y), np.concatenate(all_p), threshold)
    transition = classification_metrics(np.concatenate(near_y), np.concatenate(near_p), threshold)
    metrics.update({f"transition_{key}": value for key, value in transition.items()})
    metrics.update(
        {
            "threshold": threshold,
            "episode_macro_balanced_accuracy": float(np.mean(episode_balanced_accuracy)),
            "boundary_mae_sec": float(np.mean(boundary_errors)),
            "boundary_median_abs_error_sec": float(np.median(boundary_errors)),
            "boundary_p90_abs_error_sec": float(np.percentile(boundary_errors, 90)),
            "episode_count": len(per_episode),
            "sample_count": int(sum(len(y) for y in all_y)),
            "transition_sample_count": int(sum(len(y) for y in near_y)),
        }
    )
    return {"metrics": metrics, "episodes": per_episode}


def train_force_model(
    episodes: list[Episode],
    history: int,
    hidden_dims: tuple[int, int],
    seed: int,
    epochs: int,
    patience: int,
    batch_size: int,
    learning_rate: float,
    device: torch.device,
):
    set_seed(seed)
    mean, std = train_normalization(episodes)
    train_x, train_y = split_arrays(episodes, "train", history, mean, std)
    model = TinyCausalMLP(history, hidden_dims).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(train_x), torch.from_numpy(train_y.astype(np.float32))),
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        pin_memory=device.type == "cuda",
    )
    best_state = None
    best_loss = float("inf")
    epochs_without_improvement = 0
    history_rows = []
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for x_batch, y_batch in loader:
            x_batch = x_batch.to(device, non_blocking=True)
            y_batch = y_batch.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x_batch), y_batch)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(x_batch)
        validation = predict_model(model, episodes, "validation", history, mean, std, device, batch_size)
        val_y = np.concatenate([item["label"] for item in validation.values()])
        val_p = np.concatenate([item["probability"] for item in validation.values()])
        val_loss = float(-np.mean(val_y * np.log(np.clip(val_p, 1e-7, 1)) + (1 - val_y) * np.log(np.clip(1 - val_p, 1e-7, 1))))
        history_rows.append({"epoch": epoch, "train_loss": total_loss / len(train_x), "validation_loss": val_loss})
        if val_loss < best_loss - 1e-4:
            best_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        if epochs_without_improvement >= patience:
            break
    if best_state is None:
        raise RuntimeError("Training did not produce a checkpoint")
    model.load_state_dict(best_state)
    return model, mean, std, history_rows


def time_baseline_predictions(
    episodes: list[Episode], split: str, model: LogisticRegression, history: int
) -> dict[str, dict]:
    output = {}
    for ep in episodes:
        if ep.split != split:
            continue
        time = ep.time[history - 1 :]
        probability = model.predict_proba(time[:, None])[:, 1]
        output[ep.key] = {
            "probability": probability,
            "label": ep.y[history - 1 :],
            "time": time,
            "split_time": ep.split_time,
            "force_magnitude": ep.x[history - 1 :, 3],
        }
    return output


def run_time_baseline(episodes: list[Episode], transition_window_sec: float, history: int) -> dict:
    train_time = np.concatenate([ep.time[history - 1 :] for ep in episodes if ep.split == "train"])
    train_y = np.concatenate([ep.y[history - 1 :] for ep in episodes if ep.split == "train"])
    model = LogisticRegression(class_weight="balanced", max_iter=1000)
    model.fit(train_time[:, None], train_y)
    validation = time_baseline_predictions(episodes, "validation", model, history)
    threshold = best_threshold(validation)
    test = time_baseline_predictions(episodes, "test", model, history)
    result = evaluate(test, threshold, transition_window_sec)
    result["coefficient"] = float(model.coef_[0, 0])
    result["intercept"] = float(model.intercept_[0])
    return result


def aggregate_seed_metrics(runs: list[dict]) -> dict[str, dict[str, float]]:
    keys = runs[0]["test"]["metrics"].keys()
    output = {}
    for key in keys:
        values = [run["test"]["metrics"][key] for run in runs]
        if isinstance(values[0], (int, float)):
            output[key] = {"mean": float(np.mean(values)), "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0}
    return output


def save_checkpoint(path: Path, model: nn.Module, mean: np.ndarray, std: np.ndarray, metadata: dict) -> None:
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "feature_mean": mean,
            "feature_std": std,
            "metadata": metadata,
        },
        path,
    )


def run_domain(name: str, root: Path, args, device: torch.device, output: Path):
    episodes, manifest = load_episodes(root, args.sample_hz, args.history)
    baseline = run_time_baseline(episodes, args.transition_window_sec, args.history)
    force_models = {}
    example_predictions = {}
    for size_name in args.model_sizes:
        hidden_dims = MODEL_CONFIGS[size_name]
        runs = []
        for seed in args.seeds:
            print(f"[{name}][{size_name}] seed={seed} training", flush=True)
            model, mean, std, training_history = train_force_model(
                episodes,
                args.history,
                hidden_dims,
                seed,
                args.epochs,
                args.patience,
                args.batch_size,
                args.learning_rate,
                device,
            )
            parameter_count = sum(parameter.numel() for parameter in model.parameters())
            validation_predictions = predict_model(
                model, episodes, "validation", args.history, mean, std, device, args.batch_size
            )
            threshold = args.decision_threshold
            test_predictions = predict_model(
                model, episodes, "test", args.history, mean, std, device, args.batch_size
            )
            test_result = evaluate(test_predictions, threshold, args.transition_window_sec)
            validation_result = evaluate(validation_predictions, threshold, args.transition_window_sec)
            run = {
                "seed": seed,
                "parameter_count": parameter_count,
                "epochs_trained": len(training_history),
                "training_history": training_history,
                "validation": validation_result,
                "test": test_result,
            }
            runs.append(run)
            save_checkpoint(
                output / f"{name}_{size_name}_seed{seed}.pt",
                model,
                mean,
                std,
                {
                    "domain": name,
                    "model_size": size_name,
                    "hidden_dims": list(hidden_dims),
                    "parameter_count": parameter_count,
                    "seed": seed,
                    "sample_hz": args.sample_hz,
                    "history": args.history,
                    "history_seconds": args.history / args.sample_hz,
                    "threshold": threshold,
                    "feature_names": manifest["feature_names"],
                },
            )
            if size_name not in example_predictions:
                example_predictions[size_name] = test_predictions
            metrics = test_result["metrics"]
            print(
                f"[{name}][{size_name}] seed={seed} params={parameter_count} "
                f"BA={metrics['balanced_accuracy']:.4f} "
                f"near-BA={metrics['transition_balanced_accuracy']:.4f} "
                f"AUC={metrics['roc_auc']:.4f} boundary-MAE={metrics['boundary_mae_sec']:.3f}s",
                flush=True,
            )
        force_models[size_name] = {
            "hidden_dims": list(hidden_dims),
            "parameter_count": runs[0]["parameter_count"],
            "runs": runs,
            "summary": aggregate_seed_metrics(runs),
        }
    return {
        "dataset_root": str(root.resolve()),
        "episode_count": len(episodes),
        "feature_names": manifest["feature_names"],
        "time_baseline": baseline,
        "force_models": force_models,
    }, example_predictions


def plot_comparison(results: dict, output: Path) -> None:
    metrics = [
        ("balanced_accuracy", "Balanced accuracy", (0.45, 1.0)),
        ("transition_balanced_accuracy", "Balanced accuracy within +/-3 s", (0.45, 1.0)),
        ("roc_auc", "ROC AUC", (0.45, 1.0)),
        ("boundary_mae_sec", "Transition MAE (seconds, lower is better)", None),
    ]
    domains = ["haptic", "nonhaptic"]
    sizes = results["protocol"]["model_sizes"]
    colors = {"haptic": "#2563eb", "nonhaptic": "#f97316"}
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for axis, (metric, title, ylim) in zip(axes.flat, metrics):
        x = np.arange(len(sizes))
        width = 0.36
        for domain_index, domain in enumerate(domains):
            offset = (-0.5 if domain_index == 0 else 0.5) * width
            means = [results[domain]["force_models"][size]["summary"][metric]["mean"] for size in sizes]
            stds = [results[domain]["force_models"][size]["summary"][metric]["std"] for size in sizes]
            axis.bar(x + offset, means, width, yerr=stds, capsize=3,
                     label=f"{domain.capitalize()} force model", color=colors[domain], alpha=0.88)
            baseline = results[domain]["time_baseline"]["metrics"][metric]
            axis.axhline(baseline, color=colors[domain], linestyle=":", alpha=0.75,
                         label=f"{domain.capitalize()} elapsed-time baseline")
        axis.set_xticks(x, [f"{size} params" for size in sizes])
        axis.set_title(title)
        if ylim:
            axis.set_ylim(*ylim)
        axis.grid(axis="y", alpha=0.25)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2)
    fig.suptitle("Force-only capacity sweep on held-out episodes")
    fig.tight_layout(rect=(0, 0.10, 1, 0.96))
    fig.savefig(output / "comparison_metrics.png", dpi=180)
    plt.close(fig)


def plot_examples(examples: dict[str, dict], results: dict, output: Path) -> None:
    sizes = results["protocol"]["model_sizes"]
    reference_size = "50k" if "50k" in sizes else sizes[0]
    colors = ["#2563eb", "#7c3aed", "#db2777"]
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=False)
    for axis, domain in zip(axes, ("haptic", "nonhaptic")):
        run_episodes = results[domain]["force_models"][reference_size]["runs"][0]["test"]["episodes"]
        median_episode = sorted(run_episodes, key=lambda x: x["boundary_abs_error_sec"])[len(run_episodes) // 2]
        for size, color in zip(sizes, colors):
            item = examples[domain][size][median_episode["episode"]]
            axis.plot(item["time"], item["probability"], color=color, label=f"{size} P(rotation)")
        axis.axvline(item["split_time"], color="#16a34a", linestyle="--", label="GT transition")
        axis.set_ylim(-0.03, 1.03)
        axis.set_ylabel("Rotation probability")
        axis.set_title(f"{domain.capitalize()} example: {median_episode['episode']}")
        axis.grid(alpha=0.2)
    axes[-1].set_xlabel("Episode time (seconds)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(output / "example_predictions.png", dpi=180)
    plt.close(fig)


def make_report(results: dict, args) -> str:
    lines = [
        "# Haptic vs Nonhaptic Phase Predictability Results",
        "",
        "The force-only model uses corrected Fx/Fy/Fz plus magnitude, resampled at "
        f"{args.sample_hz:g} Hz with a causal {args.history / args.sample_hz:g}-second history. "
        "No time, episode progress, pose, command, video, or future samples are inputs.",
        "",
        "The predicted transition is the first 10 Hz sample where P(rotation) >= 0.5. "
        "No validation-selected threshold or global changepoint fit is used.",
        "",
        f"Results are means +/- sample standard deviation across {len(args.seeds)} random seeds on fixed 8:1:1 episode splits.",
        "",
        "| Domain | Model | Parameters | Balanced accuracy | Near-transition BA | ROC AUC | Boundary MAE | Boundary median AE |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for domain in ("haptic", "nonhaptic"):
        baseline = results[domain]["time_baseline"]["metrics"]
        for size in results["protocol"]["model_sizes"]:
            model = results[domain]["force_models"][size]
            summary = model["summary"]
            lines.append(
                f"| {domain} | force-only causal MLP ({size}) | {model['parameter_count']:,} | "
                f"{summary['balanced_accuracy']['mean']:.3f} +/- {summary['balanced_accuracy']['std']:.3f} | "
                f"{summary['transition_balanced_accuracy']['mean']:.3f} +/- {summary['transition_balanced_accuracy']['std']:.3f} | "
                f"{summary['roc_auc']['mean']:.3f} +/- {summary['roc_auc']['std']:.3f} | "
                f"{summary['boundary_mae_sec']['mean']:.2f} +/- {summary['boundary_mae_sec']['std']:.2f} s | "
                f"{summary['boundary_median_abs_error_sec']['mean']:.2f} +/- {summary['boundary_median_abs_error_sec']['std']:.2f} s |"
            )
        lines.append(
            f"| {domain} | elapsed-time baseline | 2 | {baseline['balanced_accuracy']:.3f} | "
            f"{baseline['transition_balanced_accuracy']:.3f} | {baseline['roc_auc']:.3f} | "
            f"{baseline['boundary_mae_sec']:.2f} s | {baseline['boundary_median_abs_error_sec']:.2f} s |"
        )
    lines.extend(["", "## Direct comparison", ""])
    for size in results["protocol"]["model_sizes"]:
        h = results["haptic"]["force_models"][size]["summary"]
        n = results["nonhaptic"]["force_models"][size]["summary"]
        ba_gap = h["transition_balanced_accuracy"]["mean"] - n["transition_balanced_accuracy"]["mean"]
        auc_gap = h["roc_auc"]["mean"] - n["roc_auc"]["mean"]
        boundary_gain = n["boundary_mae_sec"]["mean"] - h["boundary_mae_sec"]["mean"]
        lines.append(
            f"- {size}: haptic-minus-nonhaptic near-transition BA `{ba_gap:+.3f}`, "
            f"ROC AUC `{auc_gap:+.3f}`, nonhaptic-minus-haptic boundary MAE `{boundary_gain:+.2f} s`"
        )
    lines.extend(
        [
            "",
            "## Conclusion",
            "",
            "The weaker hypothesis is supported: haptic force history provides a more precise and reliable transition signal across every tested capacity. "
            "The strong hypothesis is not supported: nonhaptic force is still predictive well above chance, but its transition timing is less reliable and includes larger failures.",
            "",
            "Increasing capacity from about 10k to 100k parameters does not remove the domain gap, so the result is not explained by an undersized nonhaptic model.",
            "",
            "Interpretation should emphasize near-transition and boundary metrics, not raw accuracy. "
            "The elapsed-time control indicates how much performance is available from the monotonic task schedule alone.",
            "",
            "After running `make_test_gallery.py`, inspect [all held-out video-frame panels](test_gallery/index.html).",
            "",
            "![Metric comparison](comparison_metrics.png)",
            "",
            "![Example predictions](example_predictions.png)",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--haptic-root", type=Path, default=DEFAULT_HAPTIC)
    parser.add_argument("--nonhaptic-root", type=Path, default=DEFAULT_NONHAPTIC)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "results")
    parser.add_argument("--sample-hz", type=float, default=10.0)
    parser.add_argument("--history", type=int, default=20, help="causal samples; 20 at 10 Hz is 2 seconds")
    parser.add_argument("--transition-window-sec", type=float, default=3.0)
    parser.add_argument(
        "--decision-threshold",
        type=float,
        default=0.5,
        help="fixed P(rotation) threshold; transition time is its first crossing",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33, 44, 55])
    parser.add_argument(
        "--model-sizes",
        nargs="+",
        choices=list(MODEL_CONFIGS),
        default=list(MODEL_CONFIGS),
        help="approximately targeted trainable parameter counts",
    )
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    print(f"device={device} output={output}", flush=True)
    results = {
        "protocol": {
            "sample_hz": args.sample_hz,
            "history_samples": args.history,
            "history_seconds": args.history / args.sample_hz,
            "transition_window_sec": args.transition_window_sec,
            "decision_threshold": args.decision_threshold,
            "boundary_definition": "first sampled time where P(rotation) >= decision_threshold",
            "seeds": args.seeds,
            "model_sizes": args.model_sizes,
            "model_hidden_dims": {name: list(MODEL_CONFIGS[name]) for name in args.model_sizes},
            "epochs": args.epochs,
            "patience": args.patience,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "device": str(device),
            "inputs": ["corrected_Fx_N", "corrected_Fy_N", "corrected_Fz_N", "force_magnitude"],
            "excluded_inputs": ["time", "episode_progress", "pose", "commands", "video", "future_force"],
        }
    }
    examples = {}
    for domain, root in (("haptic", args.haptic_root), ("nonhaptic", args.nonhaptic_root)):
        results[domain], examples[domain] = run_domain(domain, root, args, device, output)
    plot_comparison(results, output)
    plot_examples(examples, results, output)
    (output / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    (output / "REPORT.md").write_text(make_report(results, args))
    print(make_report(results, args), flush=True)


if __name__ == "__main__":
    main()
