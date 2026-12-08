"""Dump every training / validation sample of a RoboPolicy run config ONCE, as fixed (observation, action) pairs.

The samples are produced by RoboPolicy's own RobotDataset with the config's exact feature / split / camera settings
(only k_passes = 1 and repeat = False, single process), so images, state history, force windows and action chunks
are byte-identical to what the online loader yields; video is decoded once here instead of at every training step.
Output runs/asat_pairs/<group>/<split>/: images_<cam>.npy (N, T, 3, H, W) uint8, state / force / actions .npy, and
meta.json (demo_key, frame_idx, task, task_slug, shard_id, demo_idx per sample). Every (demo, start) must appear once.
    PYTHONPATH=src python asat/build_pairs.py --config asat/configs/haptic_with_shade/fm_raw/seed0.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from policies.config import load_run_config
from policies.datasets.robot_datasetv2 import RobotDataset

ROOT = Path(__file__).resolve().parents[1]


def dump(cfg, split: str, out: Path) -> dict:
    s, tf = cfg.dataset.sampling, cfg.dataset.task_filter
    ds = RobotDataset(
        data_dir=cfg.dataset.data_dir, feature_config=cfg.feature, split=split, repeat=False, k_passes=1,
        global_seed=int(cfg.seed if s.global_seed is None else s.global_seed),
        active_window_shards=s.active_window_shards, profile_timing=False, profile_every_samples=s.profile_every_samples,
        log_stall_ms=1e9, locality_block_size=s.locality_block_size, predecode_next_block=s.predecode_next_block,
        frame_cache_max_entries=s.frame_cache_max_entries, cameras=list(cfg.dataset.cameras),
        val_fraction=cfg.dataset.split.val_fraction, split_seed=cfg.dataset.split.split_seed,
        include_task_slugs=list(tf.include_task_slugs) or None, exclude_task_slugs=list(tf.exclude_task_slugs) or None)
    t0 = time.time()
    samples = list(iter(ds))
    keys = [(str(x["demo_key"]), int(x["frame_idx"])) for x in samples]
    assert len(set(keys)) == len(keys), "a sample was produced twice"
    order = sorted(range(len(samples)), key=lambda i: keys[i])
    samples = [samples[i] for i in order]
    out.mkdir(parents=True, exist_ok=True)
    cams = list(cfg.dataset.cameras)
    for cam in cams:
        np.save(out / f"images_{cam}.npy", np.stack([x["images"][cam].numpy() for x in samples]))
    arrays = [k for k, v in samples[0].items() if torch.is_tensor(v)]
    for k in arrays:
        np.save(out / f"{k}.npy", np.stack([x[k].numpy() for x in samples]))
    meta = dict(split=split, n=len(samples), cameras=cams, arrays=arrays,
                demo_key=[str(x["demo_key"]) for x in samples], frame_idx=[int(x["frame_idx"]) for x in samples],
                task=[str(x["task"]) for x in samples], task_slug=[str(x["task_slug"]) for x in samples],
                shard_id=[int(x["shard_id"]) for x in samples], demo_idx=[int(x["demo_idx"]) for x in samples],
                shapes={k: list(samples[0][k].shape) for k in arrays} | {f"images_{c}": list(samples[0]["images"][c].shape) for c in cams},
                dtypes={k: str(samples[0][k].dtype) for k in arrays}, seconds=round(time.time() - t0, 1))
    (out / "meta.json").write_text(json.dumps(meta))
    return {k: v for k, v in meta.items() if k not in ("demo_key", "frame_idx", "task", "task_slug", "shard_id", "demo_idx")}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = load_run_config(args.config)
    group = Path(cfg.dataset.data_dir).name
    out = Path(args.out) if args.out else ROOT / "runs/asat_pairs" / group
    for split in ("train", "val"):
        print(split, json.dumps(dump(cfg, split, out / split)), flush=True)


if __name__ == "__main__":
    main()
