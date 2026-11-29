#!/usr/bin/env python
"""Offline open-loop evaluation of a trained FANUC flow policy.

Feeds the policy REAL dataset observations (exactly what the dataloader
produces: video-shard frames + hdf5 state) and evaluates the predicted action
chunks against ground truth — no robot needed. This isolates the MODEL from
the deployment stack.

Outputs, per demo, into <out>/:
  <run>__demo<k>_trace.png   full-episode "letter trace": GT XY path vs
                             stitched open-loop predictions (teacher-forced,
                             re-predicted every --exec-steps), plus an error
                             curve along the episode.
  <run>__demo<k>_chunks.png  chunk-vs-GT close-ups at t=0 and the sharpest
                             corners (K stochastic samples each).
  metrics.json               aggregated numbers for all evaluated demos.

Typical usage (everything auto-discovered from the run directory):

    python scripts/policies/offline_eval.py --run runs/msc_v2/d_dist2mm_haptic

    # several demos, GPU, custom output dir
    python scripts/policies/offline_eval.py --run runs/msc_v3/a2_5hz_haptic \
        --demos 0,3,7 --device cuda --out /tmp/eval_a2

Handles both delta and absolute action modes (auto-detected from the dataset
manifest) and n_obs_steps >= 1 (auto-detected from the checkpoint).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import h5py
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from policies.algorithms.flow_matching import FlowMatchingAlgorithm
from policies.config import load_run_config
from policies.training.input_adapters import ImageInputAdapter
from policies.training.policy_loading import load_robot_flow_policy
from policies.training.trainer import move_to_device


# --------------------------------------------------------------------------- args


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--run", type=Path, default=None,
                    help="run directory (containing checkpoints/ + run_config.resolved.json); "
                         "auto-fills --checkpoint/--config/--dataset")
    ap.add_argument("--checkpoint", type=Path, default=None,
                    help="explicit checkpoint (default: <run>/checkpoints/ckpt_final.pt, else newest)")
    ap.add_argument("--config", type=Path, default=None,
                    help="explicit run config json (default: <run>/run_config.resolved.json)")
    ap.add_argument("--dataset", type=Path, default=None,
                    help="dataset root (default: dataset.data_dir from the run config)")
    ap.add_argument("--demos", default="0",
                    help="comma-separated demo indices, or 'all'")
    ap.add_argument("--exec-steps", type=int, default=8,
                    help="re-predict every N steps in the stitched trace (mirrors deploy --exec-steps)")
    ap.add_argument("--samples", type=int, default=5,
                    help="stochastic samples per chunk close-up")
    ap.add_argument("--num-corners", type=int, default=3,
                    help="sharpest corners to close-up per demo (plus t=0)")
    ap.add_argument("--device", default=None, help="cuda / cpu (default: cuda if available)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None,
                    help="output directory (default: <run>/offline_eval)")
    return ap.parse_args()


def resolve_paths(args: argparse.Namespace) -> tuple[Path, Path, Path, Path, str]:
    if args.run is None and (args.checkpoint is None or args.config is None):
        sys.exit("ERROR: pass --run RUNDIR, or both --checkpoint and --config")
    run_dir = args.run
    ckpt = args.checkpoint
    if ckpt is None:
        final = run_dir / "checkpoints/ckpt_final.pt"
        cands = sorted((run_dir / "checkpoints").glob("*.pt"), key=lambda p: p.stat().st_mtime)
        ckpt = final if final.exists() else (cands[-1] if cands else None)
        if ckpt is None:
            sys.exit(f"ERROR: no checkpoint under {run_dir}/checkpoints/")
    config = args.config or (run_dir / "run_config.resolved.json")
    if not config.exists():
        sys.exit(f"ERROR: config not found: {config}")
    cfg = json.loads(config.read_text())
    dataset = args.dataset or Path(cfg["dataset"]["data_dir"])
    if not dataset.exists():
        sys.exit(f"ERROR: dataset not found: {dataset} (override with --dataset)")
    run_name = (run_dir.name if run_dir is not None else ckpt.parent.parent.name)
    out = args.out or ((run_dir or ckpt.parent.parent) / "offline_eval")
    return ckpt, config, dataset, out, run_name


# --------------------------------------------------------------------------- data


def find_slug_dir(dataset_root: Path) -> Path:
    for child in sorted(dataset_root.iterdir()):
        if (child / "shards").is_dir():
            return child
    raise FileNotFoundError(f"no <slug>/shards under {dataset_root}")


def detect_action_mode(slug_dir: Path) -> str:
    manifest = slug_dir / "demo_manifest.json"
    if manifest.exists():
        mode = json.loads(manifest.read_text()).get("action_mode")
        if mode in ("delta", "absolute"):
            return mode
    return "delta"


def count_demos(slug_dir: Path) -> int:
    n = 0
    for sp in sorted((slug_dir / "shards").glob("shard_*.hdf5")):
        with h5py.File(sp, "r") as f:
            n += len(f["data"])
    return n


def load_demo_arrays(slug_dir: Path, demo_idx: int) -> dict:
    seen = 0
    for sp in sorted((slug_dir / "shards").glob("shard_*.hdf5")):
        with h5py.File(sp, "r") as f:
            keys = sorted(f["data"].keys())
            if demo_idx < seen + len(keys):
                g = f[f"data/{keys[demo_idx - seen]}"]
                return {
                    "demo_key": keys[demo_idx - seen],
                    "actions": g["actions"][:].astype(np.float32),
                    "eef_pos": g["obs/robot0_eef_pos"][:].astype(np.float32),
                    "eef_quat": g["obs/robot0_eef_quat"][:].astype(np.float32),
                    "gripper": g["obs/robot0_gripper_qpos"][:].astype(np.float32),
                }
            seen += len(keys)
    raise IndexError(f"demo {demo_idx} not found")


def read_frames(slug_dir: Path, cam: str, demo_key: str, indices: set[int]) -> dict[int, np.ndarray]:
    """BGR 256x256 frames for demo_key at per-demo indices (as the dataloader reads them)."""
    vdir = slug_dir / "videos_shards" / cam
    for jpath in sorted(vdir.glob("shard_*.json")):
        meta = json.loads(jpath.read_text())
        for seg in meta.get("segments", []):
            if seg["demo_key"] != demo_key:
                continue
            start = int(seg["frame_start"])
            cap = cv2.VideoCapture(str(jpath.with_suffix(".mp4")))
            out: dict[int, np.ndarray] = {}
            for t in sorted(indices):
                cap.set(cv2.CAP_PROP_POS_FRAMES, start + int(t))
                ok, bgr = cap.read()
                if not ok:
                    cap.release()
                    raise RuntimeError(f"failed to read {cam} frame {start + t}")
                out[int(t)] = bgr.astype(np.uint8, copy=False)
            cap.release()
            return out
    raise FileNotFoundError(f"demo {demo_key} not found in {vdir}")


# ----------------------------------------------------------------- model wrapper


class Evaluator:
    """Loads a policy once and predicts chunks from dataset observations."""

    def __init__(self, checkpoint: Path, config: Path, device: torch.device):
        cfg = load_run_config(config)
        self.policy = load_robot_flow_policy(checkpoint, device=device)
        self.policy.model.eval()
        self.flow_algo = FlowMatchingAlgorithm(config=cfg.algo)
        self.adapter = ImageInputAdapter(
            feature_config=self.policy.feature_config, cameras=tuple(self.policy.cameras)
        )
        self.device = device
        self.horizon = int(self.policy.model.horizon)
        self.n_obs = int(getattr(self.policy.model, "n_obs_steps", 1))
        self.cameras = list(self.policy.cameras)

    def obs_indices(self, t: int) -> list[int]:
        """History indices [t-H+1 .. t], clamped at 0 (matches dataloader padding)."""
        return [max(0, t - k) for k in range(self.n_obs - 1, -1, -1)]

    @torch.no_grad()
    def predict(self, demo: dict, frames: dict[str, dict[int, np.ndarray]], t: int,
                samples: int = 1) -> np.ndarray:
        """Returns (samples, horizon, 7) denormalized actions predicted at time t."""
        idxs = self.obs_indices(t)
        states = np.stack(
            [np.concatenate([demo["eef_pos"][i], demo["eef_quat"][i], demo["gripper"][i]]) for i in idxs]
        )  # (H, 9)
        image_payload = {
            cam: torch.from_numpy(np.stack([frames[cam][i] for i in idxs])[None, ...])
            .permute(0, 1, 4, 2, 3)
            .to(torch.uint8)
            for cam in self.cameras
        }  # (1, H, 3, 256, 256)
        raw_batch = {
            "state": torch.from_numpy(states[None, ...]).float(),
            "images": image_payload,
            "task_indices": torch.zeros((1, 2), dtype=torch.long),
        }
        batch = self.policy.processor(move_to_device(raw_batch, self.device))
        infer_kwargs = self.adapter.pack_infer(batch)
        preds = []
        for _ in range(int(samples)):
            pred_norm = self.policy.model.generate_actions(
                flow_algo=self.flow_algo, batch_size=1, **infer_kwargs
            )
            preds.append(self.policy.denormalize_actions(pred_norm).cpu().numpy()[0])
        return np.stack(preds).astype(np.float32)


# ----------------------------------------------------------------- geometry utils


def chunk_to_path(chunk: np.ndarray, origin: np.ndarray, action_mode: str) -> np.ndarray:
    """(N,7) action chunk -> (N,3) positions, in meters."""
    if action_mode == "absolute":
        return chunk[:, :3].astype(np.float64)
    return origin[None, :] + np.cumsum(chunk[:, :3], axis=0)


def pick_corner_indices(actions: np.ndarray, action_mode: str, horizon: int, k: int) -> list[int]:
    if action_mode == "absolute":
        d = np.diff(actions[:, :3], axis=0, prepend=actions[:1, :3])
    else:
        d = actions[:, :3]
    norms = np.linalg.norm(d, axis=1)
    T = len(d)
    ang = np.zeros(T)
    for t in range(1, T):
        if norms[t - 1] > 1e-4 and norms[t] > 1e-4:
            c = np.dot(d[t - 1], d[t]) / (norms[t - 1] * norms[t])
            ang[t] = np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))
    picked: list[int] = []
    for t in np.argsort(-ang):
        if ang[t] < 30.0:
            break
        start = max(0, int(t) - horizon // 3)
        if start + horizon > T:
            continue
        if all(abs(start - p) >= horizon for p in picked):
            picked.append(start)
        if len(picked) >= k:
            break
    return picked


# ----------------------------------------------------------------- per-demo eval


def eval_demo(ev: Evaluator, slug_dir: Path, demo_idx: int, action_mode: str,
              args: argparse.Namespace, out_dir: Path, run_name: str) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    demo = load_demo_arrays(slug_dir, demo_idx)
    T = len(demo["actions"])
    H, horizon = ev.n_obs, ev.horizon

    # ---- which timesteps we predict at
    stitch_ts = list(range(0, T - horizon, int(args.exec_steps)))
    corner_ts = pick_corner_indices(demo["actions"], action_mode, horizon, args.num_corners)
    chunk_ts = [0] + corner_ts

    # ---- read every frame we will need, once
    need: set[int] = set()
    for t in stitch_ts + chunk_ts:
        need.update(ev.obs_indices(t))
    frames = {cam: read_frames(slug_dir, cam, demo["demo_key"], need) for cam in ev.cameras}

    # ---- stitched open-loop trace (teacher-forced re-prediction every exec_steps)
    seg_pred, seg_gt, chunk_end_err = [], [], []
    for t in stitch_ts:
        pred = ev.predict(demo, frames, t, samples=1)[0]           # (horizon, 7)
        gt = demo["actions"][t : t + horizon]
        origin = demo["eef_pos"][t].astype(np.float64)
        p_path = chunk_to_path(pred, origin, action_mode)
        g_path = chunk_to_path(gt, origin, action_mode)
        seg_pred.append(p_path[: args.exec_steps])
        seg_gt.append(g_path[: args.exec_steps])
        chunk_end_err.append(float(np.linalg.norm(p_path[-1] - g_path[-1]) * 1000.0))
    exec_err = [float(np.linalg.norm(p - g, axis=1).mean() * 1000.0)
                for p, g in zip(seg_pred, seg_gt)]

    fig, (ax, ax2) = plt.subplots(
        2, 1, figsize=(9.5, 11), gridspec_kw={"height_ratios": [3.2, 1]}
    )
    gt_xy = demo["eef_pos"][:, :2] * 1000.0
    ax.plot(gt_xy[:, 0], gt_xy[:, 1], color="tab:green", lw=1.8, label="GT episode path")
    for i, p in enumerate(seg_pred):
        ax.plot(p[:, 0] * 1000.0, p[:, 1] * 1000.0, color="tab:red", lw=1.2,
                marker=".", ms=3, alpha=0.8, label="predicted (open-loop segments)" if i == 0 else None)
    ax.plot([gt_xy[0, 0]], [gt_xy[0, 1]], marker="*", ms=15, color="k", label="episode start")
    ax.set_aspect("equal"); ax.grid(alpha=0.3); ax.legend(fontsize=9)
    ax.set_xlabel("x (mm)"); ax.set_ylabel("y (mm)")
    ax.set_title(f"{run_name} — demo {demo_idx} letter trace "
                 f"({action_mode}, n_obs={H}, replan every {args.exec_steps})")
    ax2.plot(stitch_ts, exec_err, color="tab:red", lw=1.5, label="executed-steps err (mm)")
    ax2.plot(stitch_ts, chunk_end_err, color="tab:orange", lw=1.2, alpha=0.8,
             label=f"chunk endpoint err @{horizon} (mm)")
    for t in corner_ts:
        ax2.axvline(t, color="0.6", ls="--", lw=0.8)
    ax2.set_xlabel("sample index t (dashed = detected corners)")
    ax2.set_ylabel("error (mm)"); ax2.grid(alpha=0.3); ax2.legend(fontsize=8)
    fig.tight_layout()
    trace_png = out_dir / f"{run_name}__demo{demo_idx}_trace.png"
    fig.savefig(trace_png, dpi=140, bbox_inches="tight"); plt.close(fig)

    # ---- chunk close-ups at t=0 + corners
    n = len(chunk_ts)
    fig, axes = plt.subplots(1, n, figsize=(5.2 * n, 5.2))
    axes = [axes] if n == 1 else list(axes)
    corner_end_errs = {}
    for col, t in enumerate(chunk_ts):
        preds = ev.predict(demo, frames, t, samples=args.samples)
        gt = demo["actions"][t : t + horizon]
        origin = demo["eef_pos"][t].astype(np.float64)
        g_path = chunk_to_path(gt, origin, action_mode) * 1000.0
        axm = axes[col]
        lo, hi = max(0, t - 40), min(T, t + horizon + 40)
        axm.plot(demo["eef_pos"][lo:hi, 0] * 1000.0, demo["eef_pos"][lo:hi, 1] * 1000.0,
                 color="0.85", lw=1.0)
        ends = []
        for k in range(preds.shape[0]):
            p = chunk_to_path(preds[k], origin, action_mode) * 1000.0
            ends.append(p[-1])
            axm.plot(p[:, 0], p[:, 1], color="tab:red", lw=1.0, alpha=0.55, marker=".", ms=3,
                     label="predicted" if k == 0 else None)
        axm.plot(g_path[:, 0], g_path[:, 1], color="tab:green", lw=1.8, marker="o", ms=4, label="GT chunk")
        axm.plot([origin[0] * 1000.0], [origin[1] * 1000.0], marker="*", ms=14, color="k")
        axm.set_aspect("equal"); axm.grid(alpha=0.3)
        axm.set_title(f"t={t}" + (" (start)" if t == 0 else " (corner)"))
        if col == 0:
            axm.legend(fontsize=8)
        err = float(np.linalg.norm(np.mean(ends, axis=0) - g_path[-1]))
        corner_end_errs[str(t)] = round(err, 2)
    fig.suptitle(f"{run_name} — demo {demo_idx}: chunk close-ups (K={args.samples} samples)")
    fig.tight_layout()
    chunks_png = out_dir / f"{run_name}__demo{demo_idx}_chunks.png"
    fig.savefig(chunks_png, dpi=140, bbox_inches="tight"); plt.close(fig)

    m = {
        "demo": demo_idx,
        "samples_in_demo": T,
        "exec_err_mm": {"mean": round(float(np.mean(exec_err)), 2),
                        "median": round(float(np.median(exec_err)), 2),
                        "p95": round(float(np.percentile(exec_err, 95)), 2),
                        "max": round(float(np.max(exec_err)), 2)},
        "chunk_endpoint_err_mm": {"mean": round(float(np.mean(chunk_end_err)), 2),
                                  "p95": round(float(np.percentile(chunk_end_err, 95)), 2)},
        "chunk_closeup_endpoint_err_mm": corner_end_errs,
        "figures": [str(trace_png), str(chunks_png)],
    }
    print(f"  demo {demo_idx}: exec err mean={m['exec_err_mm']['mean']}mm "
          f"p95={m['exec_err_mm']['p95']}mm | endpoint mean={m['chunk_endpoint_err_mm']['mean']}mm "
          f"| t=0 closeup={corner_end_errs.get('0')}mm")
    return m


# ------------------------------------------------------------------------- main


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    ckpt, config, dataset, out_dir, run_name = resolve_paths(args)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    out_dir.mkdir(parents=True, exist_ok=True)

    slug_dir = find_slug_dir(dataset)
    action_mode = detect_action_mode(slug_dir)
    ev = Evaluator(ckpt, config, device)

    n_demos = count_demos(slug_dir)
    demo_list = list(range(n_demos)) if args.demos.strip() == "all" else \
        [int(s) for s in args.demos.split(",") if s.strip()]
    demo_list = [d for d in demo_list if 0 <= d < n_demos]

    print(f"run={run_name}  ckpt={ckpt.name}  action_mode={action_mode}  "
          f"n_obs={ev.n_obs}  horizon={ev.horizon}  device={device}")
    print(f"dataset={dataset}  demos={demo_list}  ->  {out_dir}")

    results = [eval_demo(ev, slug_dir, d, action_mode, args, out_dir, run_name) for d in demo_list]

    summary = {
        "run": run_name,
        "checkpoint": str(ckpt),
        "dataset": str(dataset),
        "action_mode": action_mode,
        "n_obs_steps": ev.n_obs,
        "horizon": ev.horizon,
        "exec_steps": int(args.exec_steps),
        "overall_exec_err_mm_mean": round(float(np.mean([r["exec_err_mm"]["mean"] for r in results])), 2),
        "overall_endpoint_err_mm_mean": round(
            float(np.mean([r["chunk_endpoint_err_mm"]["mean"] for r in results])), 2),
        "demos": results,
    }
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2))
    print(f"\noverall: exec err {summary['overall_exec_err_mm_mean']}mm, "
          f"endpoint err {summary['overall_endpoint_err_mm_mean']}mm")
    print(f"metrics -> {out_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
