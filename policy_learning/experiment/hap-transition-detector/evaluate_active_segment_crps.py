#!/usr/bin/env python3
"""Evaluate accumulated probabilities on GT-blind force-active segments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from evaluate_accumulated_probability import accumulate_probability
from train_compare import DEFAULT_HAPTIC, DEFAULT_NONHAPTIC, TinyCausalMLP, load_episodes, predict_model


DEFAULT_RESULTS_ROOT = Path(__file__).resolve().parent / "results"
DOMAIN_COLORS = {"haptic": "#2563eb", "nonhaptic": "#f97316"}


def moving_average(values: np.ndarray, samples: int) -> np.ndarray:
    if samples <= 1:
        return values.astype(np.float64, copy=True)
    left = samples // 2
    right = samples - 1 - left
    kernel = np.ones(samples, dtype=np.float64) / samples
    padded = np.pad(values, ((left, right), (0, 0)), mode="edge")
    return np.apply_along_axis(lambda column: np.convolve(column, kernel, mode="valid"), 0, padded)


def sustained_starts(mask: np.ndarray, samples: int) -> np.ndarray:
    if len(mask) < samples:
        return np.empty(0, dtype=np.int64)
    counts = np.convolve(mask.astype(np.int64), np.ones(samples, dtype=np.int64), mode="valid")
    return np.flatnonzero(counts >= samples)


def detect_force_active_segment(
    time: np.ndarray,
    force_xyz: np.ndarray,
    sample_hz: float,
    smooth_sec: float,
    baseline_sec: float,
    relative_threshold: float,
    noise_multiplier: float,
    release_ratio: float,
    onset_hold_sec: float,
    release_hold_sec: float,
    boundary_padding_sec: float,
) -> dict:
    smooth_samples = max(1, int(round(smooth_sec * sample_hz)))
    baseline_samples = min(len(force_xyz), max(3, int(round(baseline_sec * sample_hz))))
    onset_samples = max(1, int(round(onset_hold_sec * sample_hz)))
    release_samples = max(1, int(round(release_hold_sec * sample_hz)))
    smoothed = moving_average(np.asarray(force_xyz, dtype=np.float64), smooth_samples)
    baseline = np.median(smoothed[:baseline_samples], axis=0)
    activity = np.linalg.norm(smoothed - baseline, axis=1)
    peak = float(np.percentile(activity, 99))
    baseline_noise = float(np.percentile(activity[:baseline_samples], 95))
    high_threshold = max(noise_multiplier * baseline_noise, relative_threshold * peak, 1e-6)
    low_threshold = release_ratio * high_threshold

    high_runs = sustained_starts(activity >= high_threshold, onset_samples)
    if not len(high_runs):
        raise ValueError("No sustained force onset found")
    first_high = int(high_runs[0])
    prior_low = np.flatnonzero(activity[:first_high] < low_threshold)
    start_index = int(prior_low[-1] + 1) if len(prior_low) else 0

    terminal_baseline = np.median(smoothed[-baseline_samples:], axis=0)
    release_activity = np.linalg.norm(smoothed - terminal_baseline, axis=1)
    release_peak = float(np.percentile(release_activity, 99))
    terminal_noise = float(np.percentile(release_activity[-baseline_samples:], 95))
    release_high_threshold = max(
        noise_multiplier * terminal_noise,
        relative_threshold * release_peak,
        1e-6,
    )
    release_low_threshold = release_ratio * release_high_threshold
    high_after_start = np.flatnonzero(
        (release_activity >= release_high_threshold) & (np.arange(len(release_activity)) >= first_high)
    )
    if not len(high_after_start):
        raise ValueError("No sustained force activity found before terminal release")
    last_high = int(high_after_start[-1])
    release_runs = sustained_starts(
        (release_activity < release_low_threshold) & (np.arange(len(release_activity)) > last_high),
        release_samples,
    )
    end_index = int(release_runs[0]) if len(release_runs) else len(activity) - 1

    padding_samples = max(0, int(round(boundary_padding_sec * sample_hz)))
    start_index = max(0, start_index - padding_samples)
    end_index = min(len(activity) - 1, end_index + padding_samples)
    if end_index <= start_index:
        raise ValueError("Detected force-active segment is empty")
    return {
        "start_index": start_index,
        "end_index": end_index,
        "start_sec": float(time[start_index]),
        "end_sec": float(time[end_index]),
        "duration_sec": float(time[end_index] - time[start_index]),
        "high_threshold": high_threshold,
        "low_threshold": low_threshold,
        "peak_activity": peak,
        "baseline_noise": baseline_noise,
        "baseline_force_xyz": baseline.tolist(),
        "terminal_force_xyz": terminal_baseline.tolist(),
        "release_high_threshold": release_high_threshold,
        "release_low_threshold": release_low_threshold,
        "release_peak_activity": release_peak,
        "terminal_noise": terminal_noise,
        "release_fallback_to_episode_end": not len(release_runs),
        "activity": activity,
        "release_activity": release_activity,
    }


def score_episode(item: dict, segment: dict) -> dict:
    time = np.asarray(item["time"], dtype=np.float64)
    mask = (time >= segment["start_sec"]) & (time <= segment["end_sec"])
    if mask.sum() < 2:
        raise ValueError("Too few model samples inside force-active segment")
    active_time = time[mask]
    raw = np.asarray(item["probability"], dtype=np.float64)[mask]
    gt = np.asarray(item["label"], dtype=np.float64)[mask]
    accumulated = accumulate_probability(raw)
    squared_error = (accumulated - gt) ** 2
    absolute_error = np.abs(accumulated - gt)
    duration = float(active_time[-1] - active_time[0])
    normalized_time = (active_time - active_time[0]) / duration
    split_time = float(item["split_time"])
    return {
        "active_start_sec": float(active_time[0]),
        "active_end_sec": float(active_time[-1]),
        "active_duration_sec": duration,
        "gt_transition_sec": split_time,
        "normalized_gt_position": float((split_time - active_time[0]) / duration),
        "active_normalized_crps": float(np.mean(squared_error)),
        "active_normalized_l1": float(np.mean(absolute_error)),
        "active_crps_sec": float(np.trapezoid(squared_error, active_time)),
        "time": active_time,
        "normalized_time": normalized_time,
        "raw": raw,
        "accumulated": accumulated,
        "gt": gt,
        "squared_error": squared_error,
    }


def mean_std(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "std": float(array.std(ddof=1)) if len(array) > 1 else 0.0,
    }


def summarize_runs(runs: list[dict]) -> dict[str, dict[str, float]]:
    metric_names = ("active_normalized_crps", "active_normalized_l1", "active_crps_sec")
    output = {}
    for metric in metric_names:
        per_seed = [float(np.mean([episode[metric] for episode in run["episodes"]])) for run in runs]
        output[metric] = mean_std(per_seed)
    return output


def serializable_episode(score: dict, episode: str) -> dict:
    return {
        "episode": episode,
        **{
            key: value
            for key, value in score.items()
            if key
            not in {
                "time",
                "normalized_time",
                "raw",
                "accumulated",
                "gt",
                "squared_error",
            }
        },
    }


def make_report(output: dict) -> str:
    protocol = output["protocol"]
    lines = [
        "# Force-active Normalized CRPS",
        "",
        (
            "Force-active boundaries are detected without GT using the same 3-axis force-deviation "
            "rule in both domains. Accumulation is reset to zero at detected start."
        ),
        "",
        (
            "Active-normalized CRPS is the mean squared difference between accumulated probability "
            "and the GT step over start-to-end samples. It is dimensionless, bounded in [0, 1], "
            "and does not multiply by episode duration. Lower is better."
        ),
        "",
        "## Detailed calculation",
        "",
        "For episode $e$, let $s_e$ and $r_e$ be the detected force-active start and release indices, "
        "respectively, and let $N_e = r_e-s_e+1$ be the number of evaluated samples. The force "
        "detector does not use the transition GT. Accumulation is restarted at zero at $s_e$, so "
        "model output before the detected force onset cannot affect the score.",
        "",
        "At active-segment sample $j \\in \\{0,\\ldots,N_e-1\\}$, the frozen model produces a raw "
        "transition probability $p_{e,j} \\in [0,1]$. Its accumulated transition probability is",
        "",
        "$$",
        "A_{e,-1}=0, \\qquad",
        "A_{e,j}=A_{e,j-1}+(1-A_{e,j-1})p_{e,j}.",
        "$$",
        "",
        "Equivalently,",
        "",
        "$$",
        "A_{e,j}=1-\\prod_{m=0}^{j}(1-p_{e,m}).",
        "$$",
        "",
        "Thus, each new output $p_{e,j}$ is applied only to the probability mass that has not yet "
        "transitioned. For example, two successive outputs of 0.1 give "
        "$A_{e,1}=1-(1-0.1)^2=0.19$, not 0.20.",
        "",
        "Let $t_{e,j}$ be the sample time and $\\tau_e$ the annotated transition time. The observed "
        "event-time CDF is the GT step function",
        "",
        "$$",
        "Y_{e,j}=\\mathbf{1}[t_{e,j} \\ge \\tau_e].",
        "$$",
        "",
        "The per-episode active-normalized CRPS reported here is the discrete mean squared distance "
        "between the predicted accumulated CDF and the observed GT CDF:",
        "",
        "$$",
        "\\operatorname{nCRPS}_e=\\frac{1}{N_e}\\sum_{j=0}^{N_e-1}",
        "\\left(A_{e,j}-Y_{e,j}\\right)^2.",
        "$$",
        "",
        "This is the uniformly sampled discrete counterpart of CRPS after mapping the detected active "
        "interval to normalized progress $u=(t-t_{e,0})/(t_{e,N_e-1}-t_{e,0}) \\in [0,1]$:",
        "",
        "$$",
        "\\operatorname{nCRPS}_e \\approx \\int_0^1",
        "\\left(F_e(u)-\\mathbf{1}[u \\ge u_{e}^{*}]\\right)^2\\,du,",
        "\\qquad",
        "u_e^{*}=\\frac{\\tau_e-t_{e,0}}{t_{e,N_e-1}-t_{e,0}}.",
        "$$",
        "",
        "Normalizing to $u \\in [0,1]$ removes the direct multiplicative effect of episode duration. "
        "The score lies in $[0,1]$ and lower is better: 0 means that the accumulated curve exactly "
        "matches the GT step at every evaluated sample. Probability assigned too early and probability "
        "missing after the GT transition both increase the score.",
        "",
        "For reference, the two companion metrics in the table are",
        "",
        "$$",
        "\\operatorname{nL1}_e=\\frac{1}{N_e}\\sum_{j=0}^{N_e-1}|A_{e,j}-Y_{e,j}|,",
        "$$",
        "",
        "and the duration-dependent score",
        "",
        "$$",
        "\\operatorname{CRPSsec}_e=\\int_{t_{e,0}}^{t_{e,N_e-1}}",
        "\\left(F_e(t)-\\mathbf{1}[t \\ge \\tau_e]\\right)^2\\,dt,",
        "$$",
        "",
        "which is evaluated with the trapezoidal rule and has units of seconds. It is included only as "
        "a duration-sensitive reference; the principal metric is active-normalized CRPS.",
        "",
        "For each model size and seed, episode scores are first macro-averaged:",
        "",
        "$$",
        "S_q=\\frac{1}{E}\\sum_{e=1}^{E}\\operatorname{nCRPS}_{e,q},",
        "$$",
        "",
        "where $q$ indexes the random seed and every episode has equal weight. The table reports the "
        "mean of $S_q$ and the sample standard deviation across the five seeds ($q \\in "
        "\\{11,22,33,44,55\\}$).",
        "",
        "## Meaning of the random-seed values",
        "",
        "The values 11, 22, 33, 44, and 55 are arbitrary reproducibility identifiers for five "
        "independent training runs. At the start of each run, the selected value seeds Python's "
        "random generator, NumPy, PyTorch on the CPU, PyTorch on all available CUDA devices, and the "
        "PyTorch DataLoader generator. Consequently, it controls stochastic training details such as "
        "network-parameter initialization, shuffled mini-batch order, and dropout masks.",
        "",
        "Each seed trains a new checkpoint from scratch while keeping the model architecture, "
        "hyperparameters, input episodes, and fixed 8:1:1 train/validation/test episode split unchanged. "
        "Therefore, these seeds are not cross-validation folds, do not create five different test "
        "sets, and do not change the GT force-active boundaries. Once a checkpoint and episode are "
        "fixed, the post-hoc probability accumulation and CRPS calculation are deterministic.",
        "",
        "The integer values themselves have no ordering or scientific meaning; they simply select "
        "different reproducible random-number streams. Using five seeds estimates sensitivity to "
        "stochastic optimization. A one-seed result is a valid result for that single trained model, "
        "but it does not quantify run-to-run training variability.",
        "",
        "| Domain | Model | Active-normalized CRPS | Active-normalized L1 | Active CRPS (s) |",
        "|---|---:|---:|---:|---:|",
    ]
    for domain in ("haptic", "nonhaptic"):
        for size in protocol["model_sizes"]:
            summary = output[domain][size]["summary"]
            lines.append(
                f"| {domain} | {size} | "
                f"{summary['active_normalized_crps']['mean']:.3f} +/- {summary['active_normalized_crps']['std']:.3f} | "
                f"{summary['active_normalized_l1']['mean']:.3f} +/- {summary['active_normalized_l1']['std']:.3f} | "
                f"{summary['active_crps_sec']['mean']:.2f} +/- {summary['active_crps_sec']['std']:.2f} |"
            )
    lines.extend(
        [
            "",
            "## Nonhaptic / haptic normalized-CRPS ratio",
            "",
            "| Model | Ratio | Haptic relative reduction |",
            "|---:|---:|---:|",
        ]
    )
    for size in protocol["model_sizes"]:
        haptic = output["haptic"][size]["summary"]["active_normalized_crps"]["mean"]
        nonhaptic = output["nonhaptic"][size]["summary"]["active_normalized_crps"]["mean"]
        lines.append(f"| {size} | {nonhaptic / haptic:.2f}x | {100 * (1 - haptic / nonhaptic):.1f}% |")
    lines.extend(
        [
            "",
            "## Boundary detector",
            "",
            f"- smoothing: {protocol['force_boundary']['smooth_sec']:g} s centered moving average",
            f"- initial baseline: {protocol['force_boundary']['baseline_sec']:g} s component-wise median",
            "- activity: L2 distance of smoothed Fx/Fy/Fz from the initial baseline vector",
            f"- onset high threshold: max({protocol['force_boundary']['noise_multiplier']:g} x baseline noise, "
            f"{protocol['force_boundary']['relative_threshold']:g} x episode 99th-percentile activity)",
            "- end: return toward a separately estimated terminal force baseline",
            f"- release low threshold: {protocol['force_boundary']['release_ratio']:g} x terminal high threshold",
            f"- fixed boundary padding: {protocol['force_boundary']['boundary_padding_sec']:g} s",
            "- GT labels are not used for boundary detection",
            "",
            "## Fixed-threshold transition-time MAE",
            "",
            "Transition-time mean absolute error (Time MAE) is reported as a complementary timing "
            "metric. Unlike active-normalized CRPS, it uses the raw model probability, applies a "
            "fixed decision threshold, and measures error on the original force timeline in seconds. "
            "It does not use accumulated probability or the detected force-active start and release "
            "boundaries.",
            "",
            "For episode $e$, random seed $q$, and model sample $j$, let $p_{e,q,j}$ be the raw "
            "predicted rotation probability at time $t_{e,j}$. With the fixed threshold $\\theta=0.5$, "
            "the predicted transition index and time are",
            "",
            "$$",
            "\\hat{k}_{e,q}=\\min\\{j:p_{e,q,j}\\ge\\theta\\},",
            "\\qquad",
            "\\hat{\\tau}_{e,q}=t_{e,\\hat{k}_{e,q}}.",
            "$$",
            "",
            "Therefore, the prediction is the first available 10 Hz sample whose probability is at "
            "least 0.5. The threshold is fixed in advance and is not selected separately for either "
            "domain, model capacity, seed, validation set, or test set. Equality is included: a "
            "probability exactly equal to 0.5 counts as a crossing.",
            "",
            "If an episode has no threshold crossing, the aggregate evaluation assigns the next "
            "hypothetical sample after the final model sample,",
            "",
            "$$",
            "\\hat{\\tau}_{e,q}=t_{e,J_e-1}+\\Delta t_e,",
            "$$",
            "",
            "where $J_e$ is the number of model samples and $\\Delta t_e$ is the median sampling "
            "interval (0.1 s for the 10 Hz data). This finite fallback ensures that a missed transition "
            "remains in the aggregate instead of being silently discarded. The visualization gallery "
            "marks such a case as `no crossing`; the five-seed summary is calculated by the aggregate "
            "evaluator using the fallback above.",
            "",
            "Given the annotated GT transition time $\\tau_e$, the signed and absolute timing errors are",
            "",
            "$$",
            "d_{e,q}=\\hat{\\tau}_{e,q}-\\tau_e,",
            "\\qquad",
            "a_{e,q}=|d_{e,q}|.",
            "$$",
            "",
            "A negative signed error denotes an early prediction and a positive signed error denotes "
            "a late prediction. Time MAE discards the sign, so equally large early and late errors "
            "receive the same penalty.",
            "",
            "For one independently trained seed, the episode-macro Time MAE is",
            "",
            "$$",
            "M_q=\\frac{1}{E}\\sum_{e=1}^{E}a_{e,q},",
            "$$",
            "",
            "where $E=20$ held-out test episodes per domain. Each episode has equal weight regardless "
            "of its duration. For $Q=5$ seeds, $q\\in\\{11,22,33,44,55\\}$, the reported value is "
            "the mean of the five seed-level MAEs,",
            "",
            "$$",
            "\\bar{M}=\\frac{1}{Q}\\sum_{q=1}^{Q}M_q,",
            "$$",
            "",
            "and the uncertainty shown after the plus/minus sign is the sample standard deviation "
            "across seeds,",
            "",
            "$$",
            "s_M=\\sqrt{\\frac{1}{Q-1}\\sum_{q=1}^{Q}(M_q-\\bar{M})^2}.",
            "$$",
            "",
            "Time MAE is non-negative, has units of seconds, and is better when closer to zero. A "
            "value of 0 means that the first threshold-crossing sample coincides with the annotated GT "
            "time at the available 0.1 s sampling resolution. Because it depends on the fixed threshold "
            "and retains the physical time scale, it answers a different question from active-normalized "
            "CRPS: Time MAE measures the timing of a hard decision, whereas active-normalized CRPS "
            "evaluates the complete accumulated probability trajectory without choosing a probability "
            "threshold. Reporting both exposes whether a model produces a well-shaped transition "
            "distribution and whether its operational threshold crossing occurs at the correct time.",
            "",
        ]
    )
    return "\n".join(lines)


def plot_boundary_audit(episodes_by_domain: dict, segments_by_domain: dict, output: Path) -> None:
    fig, axes = plt.subplots(10, 4, figsize=(18, 27), constrained_layout=True)
    for column_offset, domain in ((0, "haptic"), (2, "nonhaptic")):
        episodes = episodes_by_domain[domain]
        for index, episode in enumerate(episodes):
            row = index % 10
            column = column_offset + index // 10
            axis = axes[row, column]
            segment = segments_by_domain[domain][episode.key]
            axis.plot(episode.time, segment["activity"], color=DOMAIN_COLORS[domain], linewidth=0.8)
            axis.axhline(segment["high_threshold"], color="#64748b", linestyle=":", linewidth=0.8)
            axis.axvline(segment["start_sec"], color="#2563eb", linestyle="--", linewidth=1.0, label="start")
            axis.axvline(episode.split_time, color="#16a34a", linestyle="--", linewidth=1.0, label="GT")
            axis.axvline(segment["end_sec"], color="#dc2626", linestyle="--", linewidth=1.0, label="end")
            axis.set_title(f"{domain} · {episode.key.split('/')[-1]}", fontsize=8)
            axis.grid(alpha=0.2)
    fig.suptitle("GT-blind force-active boundary audit: blue=start, green=GT, red=end", fontsize=14)
    fig.savefig(output, dpi=140, bbox_inches="tight")
    plt.close(fig)


def plot_capacity(output_data: dict, output: Path) -> None:
    sizes = output_data["protocol"]["model_sizes"]
    x = np.arange(len(sizes))
    width = 0.36
    fig, axis = plt.subplots(figsize=(8.5, 5.2), constrained_layout=True)
    for domain_index, domain in enumerate(("haptic", "nonhaptic")):
        values = [output_data[domain][size]["summary"]["active_normalized_crps"] for size in sizes]
        means = [value["mean"] for value in values]
        stds = [value["std"] for value in values]
        offset = (-0.5 if domain_index == 0 else 0.5) * width
        bars = axis.bar(
            x + offset,
            means,
            width,
            yerr=stds,
            capsize=4,
            color=DOMAIN_COLORS[domain],
            label=domain.capitalize(),
        )
        axis.bar_label(bars, labels=[f"{value:.3f}" for value in means], padding=4, fontsize=9)
    axis.set_xticks(x, sizes)
    axis.set_ylim(bottom=0)
    axis.set_xlabel("Model capacity")
    axis.set_ylabel("Force-active normalized CRPS ↓")
    axis.set_title("Length-normalized CRPS on GT-blind force-active segments\nmean ± sample SD across five seeds")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_explanation(representatives: dict[str, dict], model_size: str, seed: int, output: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 7.2), constrained_layout=True, gridspec_kw={"height_ratios": [1, 0.6]})
    for column, domain in enumerate(("haptic", "nonhaptic")):
        score = representatives[domain]
        u = score["normalized_time"]
        color = DOMAIN_COLORS[domain]
        top, bottom = axes[0, column], axes[1, column]
        top.plot(u, score["accumulated"], color=color, linewidth=2.2, label="Accumulated CDF")
        top.step(u, score["gt"], where="post", color="#111827", linewidth=2.0, label="GT step CDF")
        top.fill_between(u, score["accumulated"], score["gt"], color="#ef4444", alpha=0.16)
        top.axvline(score["normalized_gt_position"], color="#16a34a", linestyle="--", linewidth=1.5)
        top.set_ylim(-0.03, 1.03)
        top.set_ylabel("Probability")
        top.set_title(
            f"{domain.capitalize()} · {score['episode']}\n"
            f"median-score episode · normalized CRPS={score['active_normalized_crps']:.3f}"
        )
        top.grid(alpha=0.2)
        top.legend(fontsize=8)
        bottom.plot(u, score["squared_error"], color=color, linewidth=1.8)
        bottom.fill_between(u, 0, score["squared_error"], color=color, alpha=0.28)
        bottom.axvline(score["normalized_gt_position"], color="#16a34a", linestyle="--", linewidth=1.5)
        bottom.set_xlim(0, 1)
        bottom.set_ylim(bottom=0)
        bottom.set_xlabel("Normalized force-active progress (start=0, release=1)")
        bottom.set_ylabel("Squared error")
        bottom.grid(alpha=0.2)
    fig.suptitle(
        f"Force-active normalized CRPS · {model_size}, seed {seed}\n"
        "Accumulation resets at force start; score is the mean lower-curve area over normalized progress.",
        fontsize=14,
    )
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--haptic-root", type=Path, default=DEFAULT_HAPTIC)
    parser.add_argument("--nonhaptic-root", type=Path, default=DEFAULT_NONHAPTIC)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--sample-hz", type=float, default=10.0)
    parser.add_argument("--history", type=int, default=20)
    parser.add_argument("--model-sizes", nargs="+", choices=("10k", "50k", "100k"), default=["10k", "50k", "100k"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33, 44, 55])
    parser.add_argument("--representative-model", choices=("10k", "50k", "100k"), default="50k")
    parser.add_argument("--representative-seed", type=int, default=11)
    parser.add_argument("--smooth-sec", type=float, default=0.5)
    parser.add_argument("--baseline-sec", type=float, default=2.0)
    parser.add_argument("--relative-threshold", type=float, default=0.12)
    parser.add_argument("--noise-multiplier", type=float, default=3.0)
    parser.add_argument("--release-ratio", type=float, default=0.5)
    parser.add_argument("--onset-hold-sec", type=float, default=0.3)
    parser.add_argument("--release-hold-sec", type=float, default=0.5)
    parser.add_argument("--boundary-padding-sec", type=float, default=0.2)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device(
        "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    )
    results_root = args.results_root.resolve()
    boundary_config = {
        "smooth_sec": args.smooth_sec,
        "baseline_sec": args.baseline_sec,
        "relative_threshold": args.relative_threshold,
        "noise_multiplier": args.noise_multiplier,
        "release_ratio": args.release_ratio,
        "onset_hold_sec": args.onset_hold_sec,
        "release_hold_sec": args.release_hold_sec,
        "boundary_padding_sec": args.boundary_padding_sec,
    }
    output = {
        "protocol": {
            "sample_hz": args.sample_hz,
            "history_samples": args.history,
            "model_sizes": args.model_sizes,
            "seeds": args.seeds,
            "accumulation": "reset to zero at detected force start; no reset before detected release",
            "score": "mean((accumulated_probability - GT_step)^2) over force-active samples",
            "force_boundary": boundary_config,
        }
    }
    episodes_by_domain = {}
    segments_by_domain = {}
    representative_candidates = {}
    for domain, dataset_root in (("haptic", args.haptic_root), ("nonhaptic", args.nonhaptic_root)):
        episodes, _ = load_episodes(dataset_root, args.sample_hz, args.history)
        test_episodes = [episode for episode in episodes if episode.split == "test"]
        episodes_by_domain[domain] = test_episodes
        segments = {}
        for episode in test_episodes:
            segments[episode.key] = detect_force_active_segment(
                episode.time,
                episode.x[:, :3],
                args.sample_hz,
                **boundary_config,
            )
        segments_by_domain[domain] = segments
        output[domain] = {"force_segments": {}}
        for episode in test_episodes:
            segment = segments[episode.key]
            output[domain]["force_segments"][episode.key] = {
                key: value
                for key, value in segment.items()
                if key not in {"activity", "release_activity"}
            }

        for size in args.model_sizes:
            runs = []
            for seed in args.seeds:
                checkpoint = torch.load(
                    results_root / f"{domain}_{size}_seed{seed}.pt",
                    map_location=device,
                    weights_only=False,
                )
                model = TinyCausalMLP(args.history, tuple(checkpoint["metadata"]["hidden_dims"])).to(device)
                model.load_state_dict(checkpoint["model_state_dict"])
                predictions = predict_model(
                    model,
                    episodes,
                    "test",
                    args.history,
                    np.asarray(checkpoint["feature_mean"], dtype=np.float32),
                    np.asarray(checkpoint["feature_std"], dtype=np.float32),
                    device,
                    args.batch_size,
                )
                episode_scores = []
                full_scores = []
                for key, item in predictions.items():
                    score = score_episode(item, segments[key])
                    full_scores.append({"episode": key, **score})
                    episode_scores.append(serializable_episode(score, key))
                runs.append({"seed": seed, "episodes": episode_scores})
                if size == args.representative_model and seed == args.representative_seed:
                    median = float(np.median([score["active_normalized_crps"] for score in full_scores]))
                    representative_candidates[domain] = min(
                        full_scores,
                        key=lambda score: abs(score["active_normalized_crps"] - median),
                    )
                print(
                    f"[{domain}][{size}][seed={seed}] normalized CRPS="
                    f"{np.mean([score['active_normalized_crps'] for score in episode_scores]):.4f}",
                    flush=True,
                )
            output[domain][size] = {"summary": summarize_runs(runs), "runs": runs}

    outside = []
    for domain in ("haptic", "nonhaptic"):
        for episode in episodes_by_domain[domain]:
            segment = segments_by_domain[domain][episode.key]
            if not segment["start_sec"] <= episode.split_time <= segment["end_sec"]:
                outside.append(f"{domain}:{episode.key}")
    output["protocol"]["gt_outside_detected_segment"] = outside

    json_path = results_root / "active_segment_crps_results.json"
    report_path = results_root / "ACTIVE_SEGMENT_CRPS.md"
    json_path.write_text(json.dumps(output, indent=2) + "\n")
    report_path.write_text(make_report(output))
    plot_boundary_audit(
        episodes_by_domain,
        segments_by_domain,
        results_root / "force_active_boundary_audit.png",
    )
    plot_capacity(output, results_root / "active_normalized_crps_by_capacity.png")
    plot_explanation(
        representative_candidates,
        args.representative_model,
        args.representative_seed,
        results_root / "active_normalized_crps_explanation.png",
    )
    print(f"Wrote {json_path}")
    print(f"Wrote {report_path}")
    print(f"GT outside detected segments: {len(outside)}")


if __name__ == "__main__":
    main()
