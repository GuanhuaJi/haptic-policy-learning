#!/usr/bin/env python
"""Offline open-loop chunk test: does the policy predict sharp corners?

Feeds the policy REAL training observations (video-shard frames + hdf5 state,
i.e. exactly what the dataloader would produce) and compares the predicted
action chunk against the ground-truth chunk, integrated into an XY path.

This isolates the MODEL from the deploy stack: if the predicted chunk rounds
an L-shaped corner into a diagonal here, the corner-smoothing happens in the
model itself; if it is sharp here, the problem lives in the deployment side.

Usage:
    python scripts/policies/offline_chunk_test.py \
        --checkpoint runs/msc/haptic_vision/checkpoints/ckpt_final.pt \
        --config src/policies/config/msc/haptic_vision.json \
        --dataset datasets/msc_haptic --demo 0

    # explicit sample indices instead of auto corner detection
    ... --indices 0,45,120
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


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--config", type=Path, required=True, help="run config (for algo params)")
    ap.add_argument("--dataset", type=Path, required=True, help="dataset root (contains <slug>/shards)")
    ap.add_argument("--demo", type=int, default=0, help="demo index within the dataset")
    ap.add_argument("--indices", default="auto",
                    help="comma-separated sample indices to test, or 'auto' = t=0 + sharpest corners")
    ap.add_argument("--num-corners", type=int, default=3, help="corners to auto-pick when --indices auto")
    ap.add_argument("--samples", type=int, default=5, help="stochastic prediction samples per index")
    ap.add_argument("--device", default=None, help="cuda / cpu (default: cuda if available)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None, help="output png (default: offline_chunk_test_<demo>.png in cwd)")
    return ap.parse_args()


def find_slug_dir(dataset_root: Path) -> Path:
    """The dataset root contains one <slug>/ dir holding shards/ + videos_shards/."""
    for child in sorted(dataset_root.iterdir()):
        if (child / "shards").is_dir():
            return child
    raise FileNotFoundError(f"no <slug>/shards under {dataset_root}")


def load_demo_arrays(slug_dir: Path, demo_idx: int) -> dict:
    shard_paths = sorted((slug_dir / "shards").glob("shard_*.hdf5"))
    seen = 0
    for sp in shard_paths:
        with h5py.File(sp, "r") as f:
            keys = sorted(f["data"].keys())
            if demo_idx < seen + len(keys):
                key = keys[demo_idx - seen]
                g = f[f"data/{key}"]
                return {
                    "demo_key": key,
                    "actions": g["actions"][:].astype(np.float32),
                    "eef_pos": g["obs/robot0_eef_pos"][:].astype(np.float32),
                    "eef_quat": g["obs/robot0_eef_quat"][:].astype(np.float32),
                    "gripper": g["obs/robot0_gripper_qpos"][:].astype(np.float32),
                }
            seen += len(keys)
    raise IndexError(f"demo {demo_idx} not found across {len(shard_paths)} shards")


def read_frames(slug_dir: Path, cam: str, demo_key: str, indices: list[int]) -> dict[int, np.ndarray]:
    """Read BGR 256x256 frames for demo_key at the given per-demo indices.

    Frames are stored exactly as the training dataloader reads them (cv2/BGR),
    so feeding them back reproduces the training-time observation.
    """
    vdir = slug_dir / "videos_shards" / cam
    for jpath in sorted(vdir.glob("shard_*.json")):
        meta = json.loads(jpath.read_text())
        for seg in meta.get("segments", []):
            if seg["demo_key"] != demo_key:
                continue
            start = int(seg["frame_start"])
            cap = cv2.VideoCapture(str(jpath.with_suffix(".mp4")))
            out: dict[int, np.ndarray] = {}
            for t in sorted(set(indices)):
                cap.set(cv2.CAP_PROP_POS_FRAMES, start + int(t))
                ok, bgr = cap.read()
                if not ok:
                    cap.release()
                    raise RuntimeError(f"failed to read {cam} frame {start + t} from {jpath.with_suffix('.mp4')}")
                out[int(t)] = bgr.astype(np.uint8, copy=False)
            cap.release()
            return out
    raise FileNotFoundError(f"demo {demo_key} not found in {vdir}")


def pick_corner_indices(actions: np.ndarray, horizon: int, num_corners: int) -> list[int]:
    """Sharpest direction changes in the GT delta stream, placed mid-chunk."""
    d = actions[:, :3]
    norms = np.linalg.norm(d, axis=1)
    T = len(d)
    ang = np.zeros(T)
    for t in range(1, T):
        if norms[t - 1] > 1e-4 and norms[t] > 1e-4:  # ignore near-zero steps
            cosang = np.dot(d[t - 1], d[t]) / (norms[t - 1] * norms[t])
            ang[t] = np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0)))
    picked: list[int] = []
    order = np.argsort(-ang)
    for t in order:
        if ang[t] < 30.0:
            break
        # start the chunk a few steps before the corner so the corner sits mid-chunk
        start = max(0, int(t) - horizon // 3)
        if start + horizon > T:
            continue
        if all(abs(start - p) >= horizon for p in picked):  # avoid overlapping chunks
            picked.append(start)
        if len(picked) >= num_corners:
            break
    return picked


def integrate(deltas: np.ndarray, origin: np.ndarray) -> np.ndarray:
    """Cumulative path from per-step position deltas (same scheme for GT and pred)."""
    return origin[None, :] + np.cumsum(deltas[:, :3], axis=0)


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    cfg = load_run_config(args.config)
    policy = load_robot_flow_policy(args.checkpoint, device=device)
    policy.model.eval()
    flow_algo = FlowMatchingAlgorithm(config=cfg.algo)
    adapter = ImageInputAdapter(feature_config=policy.feature_config, cameras=tuple(policy.cameras))
    horizon = int(policy.model.horizon)

    slug_dir = find_slug_dir(args.dataset)
    demo = load_demo_arrays(slug_dir, args.demo)
    actions = demo["actions"]
    T = len(actions)
    print(f"demo {args.demo} ({demo['demo_key']}): {T} samples, horizon {horizon}, device {device}")

    if args.indices.strip() == "auto":
        test_idx = [0] + pick_corner_indices(actions, horizon, args.num_corners)
    else:
        test_idx = [int(s) for s in args.indices.split(",") if s.strip()]
    test_idx = [t for t in test_idx if 0 <= t <= T - horizon]
    print(f"test indices: {test_idx}")

    frames = {cam: read_frames(slug_dir, cam, demo["demo_key"], test_idx) for cam in policy.cameras}

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(test_idx)
    fig, axes = plt.subplots(1, n, figsize=(5.4 * n, 5.4))
    if n == 1:
        axes = [axes]

    for col, t in enumerate(test_idx):
        state = np.concatenate([demo["eef_pos"][t], demo["eef_quat"][t], demo["gripper"][t]], axis=0)
        image_payload = {
            cam: torch.from_numpy(frames[cam][t][None, ...]).permute(0, 3, 1, 2).unsqueeze(1).to(torch.uint8)
            for cam in policy.cameras
        }
        raw_batch = {
            "state": torch.from_numpy(state[None, None, :]).float(),
            "images": image_payload,
            "task_indices": torch.zeros((1, 2), dtype=torch.long),
        }
        batch = policy.processor(move_to_device(raw_batch, device))
        infer_kwargs = adapter.pack_infer(batch)

        preds = []
        with torch.no_grad():
            for _ in range(int(args.samples)):
                pred_norm = policy.model.generate_actions(flow_algo=flow_algo, batch_size=1, **infer_kwargs)
                preds.append(policy.denormalize_actions(pred_norm).cpu().numpy()[0].astype(np.float32))
        preds = np.stack(preds)  # (K, horizon, 7)

        gt_chunk = actions[t : t + horizon]
        origin = demo["eef_pos"][t]
        gt_path = integrate(gt_chunk, origin) * 1000.0
        origin_mm = origin * 1000.0

        ax = axes[col]
        # surrounding GT trajectory for context
        ctx = demo["eef_pos"][max(0, t - 40) : min(T, t + horizon + 40)] * 1000.0
        ax.plot(ctx[:, 0], ctx[:, 1], color="0.85", lw=1.0, label="trajectory context")
        for k in range(preds.shape[0]):
            p = integrate(preds[k], origin) * 1000.0
            ax.plot(p[:, 0], p[:, 1], color="tab:red", lw=1.0, alpha=0.55,
                    marker=".", ms=3, label="predicted chunk" if k == 0 else None)
        ax.plot(gt_path[:, 0], gt_path[:, 1], color="tab:green", lw=1.8,
                marker="o", ms=4, label="GT chunk")
        ax.plot([origin_mm[0]], [origin_mm[1]], marker="*", ms=14, color="k", label="current pos")
        ax.set_aspect("equal")
        ax.set_xlabel("x (mm)")
        ax.set_ylabel("y (mm)")
        ax.grid(True, alpha=0.3)
        ax.set_title(f"t={t}")
        if col == 0:
            ax.legend(fontsize=8)

        # numbers: per-step error and final-point error, mean over samples
        step_err = np.linalg.norm(preds[:, :, :3] - gt_chunk[None, :, :3], axis=2) * 1000.0
        final_err = np.linalg.norm(
            (integrate(preds[:, :, :3].mean(axis=0), origin) - gt_path / 1000.0)[-1]
        ) * 1000.0
        spread = np.linalg.norm(preds[:, :, :3] - preds[:, :, :3].mean(axis=0, keepdims=True), axis=2).mean() * 1000.0
        print(
            f"  t={t:4d}: per-step delta err mean={step_err.mean():.2f}mm max={step_err.max():.2f}mm | "
            f"endpoint err={final_err:.2f}mm | sample spread={spread:.2f}mm"
        )

    fig.suptitle(f"{args.checkpoint.parent.parent.name} — open-loop chunk vs GT (demo {args.demo})")
    fig.tight_layout()
    out = args.out or Path.cwd() / f"offline_chunk_test_demo{args.demo}.png"
    fig.savefig(out, dpi=140, bbox_inches="tight")
    print(f"plot -> {out}")


if __name__ == "__main__":
    main()
