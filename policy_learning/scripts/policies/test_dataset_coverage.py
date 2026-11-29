#!/usr/bin/env python
"""
Dataset coverage test — no model, no training, no video decoding.

Runs the same sampling logic as training but with a no-video FeatureConfig
so workers only read lightweight HDF5 arrays (state/action). This makes
the sweep fast while exercising the identical shard-selection, k-pass, and
locality-block logic.

Metrics reported at configurable intervals and at the end:
  - total_samples_seen       : cumulative samples yielded so far
  - unique_samples_seen      : distinct (task_slug, shard, demo, frame) tuples
  - total_samples_in_dataset : ground-truth count from shard metadata
  - coverage_pct             : unique / total × 100
  - never_seen_pct           : % of dataset never sampled
  - mean_hits / max_hits     : repetition statistics
  - per-task coverage        : breakdown of coverage per task_slug
  - samples_per_sec          : throughput

Usage:
    python scripts/policies/test_dataset_coverage.py \\
        --config src/policies/config/default_run_config_key.json \\
        [--max_samples 200000] \\
        [--report_every 10000] \\
        [--num_workers 4]
"""

from __future__ import annotations

import argparse
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from policies.utils.seeding import set_seed

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _strip_video_features(feature_config):
    """Return a copy of feature_config with all video features removed."""
    from policies.datasets.schema import FeatureConfig
    no_video = [fd for fd in feature_config.features if not fd.is_video]
    if not no_video:
        raise ValueError("feature_config has no non-video features — cannot build no-video config.")
    return FeatureConfig(features=no_video)


def _count_total_samples(dataset) -> int:
    """
    Count total valid start positions across all shards assigned to split="train"
    by loading each shard from HDF5 (no video).  This is a one-time O(shards) cost.
    """
    from policies.datasets.robot_datasetv2 import _load_shard_into_ram
    total = 0
    for meta in dataset.shards:
        cs = _load_shard_into_ram(
            dataset.data_dir,
            meta,
            cameras=[],                       # skip video sidecar loading
            feature_config=dataset.feature_config,
        )
        total += int(cs.all_starts.shape[0])
    return total


def _iter_all_keys(dataset):
    """
    Reconstruct every (task_slug, shard_id, demo_key, frame_idx) key
    from shard metadata (HDF5 only).  Used for the never-seen report.
    """
    from policies.datasets.robot_datasetv2 import _load_shard_into_ram
    for meta in dataset.shards:
        cs = _load_shard_into_ram(
            dataset.data_dir,
            meta,
            cameras=[],
            feature_config=dataset.feature_config,
        )
        for demo_id, start in zip(cs.all_demo_ids.tolist(), cs.all_starts.tolist()):
            demo = cs.demos_by_id[int(demo_id)]
            yield (demo.task_slug, int(meta.shard_id), demo.demo_key, int(start))


# ---------------------------------------------------------------------------
# Collate: keep only lightweight identity fields
# ---------------------------------------------------------------------------

def _identity_collate(batch: list[dict[str, Any]]) -> dict[str, list]:
    keys = ("task_slug", "shard_id", "demo_key", "frame_idx")
    return {k: [s[k] for s in batch] for k in keys}


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def _report(label: str, hit_counter: Counter, total_gt: int,
            elapsed: float, n_total: int) -> None:
    unique      = len(hit_counter)
    cov_pct     = unique / max(1, total_gt) * 100.0
    never       = max(0, total_gt - unique)
    never_pct   = never / max(1, total_gt) * 100.0
    mean_hits   = sum(hit_counter.values()) / max(1, unique)
    max_hits    = max(hit_counter.values()) if hit_counter else 0
    sps         = n_total / max(elapsed, 1e-9)

    print(
        f"[{label}]"
        f"  seen={n_total:>8,d}"
        f"  unique={unique:>7,d}/{total_gt:,d}"
        f"  cov={cov_pct:5.1f}%"
        f"  never={never_pct:5.1f}%"
        f"  mean_hits={mean_hits:.2f}"
        f"  max_hits={max_hits}"
        f"  {sps:,.0f} sps",
        flush=True,
    )


def _per_task_report(hit_counter: Counter, dataset) -> None:
    """Print per-task coverage breakdown."""
    from policies.datasets.robot_datasetv2 import _load_shard_into_ram

    # Ground-truth per task
    gt_per_task: dict[str, int] = defaultdict(int)
    for meta in dataset.shards:
        cs = _load_shard_into_ram(
            dataset.data_dir, meta, cameras=[],
            feature_config=dataset.feature_config,
        )
        for demo_id in cs.all_demo_ids.tolist():
            demo = cs.demos_by_id[int(demo_id)]
            gt_per_task[demo.task_slug] += 1

    # Seen per task
    seen_per_task: dict[str, set] = defaultdict(set)
    for (task_slug, shard_id, demo_key, frame_idx) in hit_counter:
        seen_per_task[task_slug].add((shard_id, demo_key, frame_idx))

    print("\nPer-task coverage:")
    for task_slug in sorted(gt_per_task):
        gt  = gt_per_task[task_slug]
        seen = len(seen_per_task.get(task_slug, set()))
        pct  = seen / max(1, gt) * 100.0
        bar  = "█" * int(pct / 2.5)   # 40 chars = 100%
        print(f"  {task_slug:<40s}  {seen:>6,d}/{gt:>6,d}  {pct:5.1f}%  {bar}")


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--config", type=str, required=True,
                   help="Path to a RunConfig JSON (same file used for training).")
    p.add_argument("--max_samples", type=int, default=200_000,
                   help="Stop after this many samples.  0 = run until Ctrl-C.")
    p.add_argument("--report_every", type=int, default=10_000,
                   help="Print a progress report every N samples.")
    p.add_argument("--num_workers", type=int, default=None,
                   help="Override DataLoader num_workers (default: use config value).")
    return p


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    from torch.utils.data import DataLoader
    from policies.config import load_run_config
    from policies.datasets.robot_datasetv2 import RobotDataset

    args   = build_parser().parse_args()
    cfg    = load_run_config(args.config)
    set_seed(cfg.seed, deterministic=bool(cfg.train.deterministic))
    print(f"Seed: {int(cfg.seed)} (deterministic={bool(cfg.train.deterministic)})", flush=True)
    sampling   = cfg.dataset.sampling
    loader_cfg = cfg.dataset.loader
    num_workers = args.num_workers if args.num_workers is not None else loader_cfg.num_workers

    # Strip video features so workers skip video decoding entirely.
    no_video_fc = _strip_video_features(cfg.feature)
    video_features_removed = [fd.key for fd in cfg.feature.features if fd.is_video]
    print(f"Video features removed for coverage test: {video_features_removed}")
    print(f"Remaining features: {[fd.key for fd in no_video_fc.features]}")

    # Build dataset (split="train", same seed/fraction as training).
    dataset_seed = int(cfg.seed if sampling.global_seed is None else sampling.global_seed)
    dataset = RobotDataset(
        data_dir=cfg.dataset.data_dir,
        cameras=[],                                   # no cameras needed
        repeat=True,
        global_seed=dataset_seed,
        k_passes=sampling.k_passes,
        active_window_shards=sampling.active_window_shards,
        locality_block_size=sampling.locality_block_size,
        predecode_next_block=False,                   # no async prefetch needed
        frame_cache_max_entries=1,                    # minimal; no frames decoded
        split="train",
        val_fraction=cfg.dataset.split.val_fraction,
        split_seed=cfg.dataset.split.split_seed,
        profile_timing=False,
        feature_config=no_video_fc,
    )

    print(f"\nShards assigned to train split: {len(dataset.shards)}")
    print("Counting ground-truth sample positions (opens HDF5 files once)…", flush=True)
    t0 = time.perf_counter()
    total_gt = _count_total_samples(dataset)
    print(f"  Total valid start positions: {total_gt:,d}  ({time.perf_counter()-t0:.1f}s)\n")

    loader = DataLoader(
        dataset,
        batch_size=loader_cfg.batch_size,
        num_workers=num_workers,
        prefetch_factor=loader_cfg.prefetch_factor if num_workers > 0 else None,
        collate_fn=_identity_collate,
        pin_memory=False,
        persistent_workers=(num_workers > 0),
    )

    hit_counter: Counter = Counter()
    n_total = 0
    t_start = time.perf_counter()
    milestone_1x_step: int | None = None   # first step when coverage >= 100%

    print(
        f"Starting coverage sweep "
        f"(max_samples={args.max_samples or '∞'}, "
        f"report_every={args.report_every:,d}, "
        f"num_workers={num_workers}, "
        f"batch_size={loader_cfg.batch_size})\n"
    )

    try:
        for batch in loader:
            batch_n = len(batch["task_slug"])
            for i in range(batch_n):
                key = (
                    batch["task_slug"][i],
                    int(batch["shard_id"][i]),
                    batch["demo_key"][i],
                    int(batch["frame_idx"][i]),
                )
                hit_counter[key] += 1
            n_total += batch_n

            # Check for 1× coverage milestone
            if milestone_1x_step is None and len(hit_counter) >= total_gt:
                milestone_1x_step = n_total
                elapsed = time.perf_counter() - t_start
                print(
                    f"\n*** 100% COVERAGE reached at {n_total:,d} samples "
                    f"({elapsed:.1f}s, ratio={n_total/total_gt:.2f}x dataset) ***\n",
                    flush=True,
                )

            if args.report_every > 0 and n_total % args.report_every < batch_n:
                elapsed = time.perf_counter() - t_start
                _report(f"step {n_total:>8,d}", hit_counter, total_gt, elapsed, n_total)

            if args.max_samples > 0 and n_total >= args.max_samples:
                break

    except KeyboardInterrupt:
        print("\n[interrupted by user]")

    elapsed = time.perf_counter() - t_start
    print()
    _report("FINAL", hit_counter, total_gt, elapsed, n_total)

    # ── Hit-count histogram ──────────────────────────────────────────────────
    if hit_counter:
        hist = Counter(hit_counter.values())
        print("\nHit-count distribution (times_hit → n_distinct_samples):")
        max_count = max(hist.values())
        for hits in sorted(hist):
            bar = "█" * min(40, hist[hits] * 40 // max_count)
            print(f"  {hits:3d}x : {hist[hits]:>7,d}  {bar}")

    # ── Per-task coverage ────────────────────────────────────────────────────
    _per_task_report(hit_counter, dataset)

    # ── Never-seen samples (first 20) ────────────────────────────────────────
    print("\nBuilding never-seen list (scans HDF5 once)…", flush=True)
    never_seen = [k for k in _iter_all_keys(dataset) if k not in hit_counter]
    if never_seen:
        print(f"Never-seen samples: {len(never_seen):,d} / {total_gt:,d} "
              f"({len(never_seen)/total_gt*100:.1f}%)")
        print("First 20:")
        for k in never_seen[:20]:
            print(f"  task={k[0]}  shard={k[1]}  demo={k[2]}  frame={k[3]}")
    else:
        print("All samples were seen at least once.")

    # ── Milestone summary ────────────────────────────────────────────────────
    if milestone_1x_step is not None:
        print(f"\n1× coverage reached after {milestone_1x_step:,d} samples "
              f"(ratio = {milestone_1x_step/total_gt:.3f}x dataset size)")
    else:
        reached = len(hit_counter)
        print(f"\nCoverage at end: {reached:,d}/{total_gt:,d} = {reached/total_gt*100:.1f}%  "
              f"(1× NOT reached in {n_total:,d} steps)")


if __name__ == "__main__":
    main()
