#!/usr/bin/env python
"""
Benchmark: per-modality timestamp alignment (small-files dataset).

Background:
`RobotDataset` currently assumes all modalities are index-aligned. However the converter
(`scripts/policies/convert_hdf5_to_small_files.py`) already writes *per-modality* time axes:

  /data/<demo_key>/modalities/actions/timestamps
  /data/<demo_key>/modalities/robot_state/timestamps
  /data/<demo_key>/modalities/env_state/timestamps
  /data/<demo_key>/modalities/images/<cam>/timestamps

This script benchmarks a simple aligner:
- choose a training sampling frequency (Hz)
- create a training time grid
- for each training timestep, pick the latest sample for each modality (timestamp <= t_train)

This script can run two benchmarks:
- **align_only**: timestamps -> indices only (no data gathering)
- **end2end**: include shard loading (HDF5 numeric + MP4 decode) and per-sample gathering for
  actions/robot/env/images using the aligned indices.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import h5py
import numpy as np


def _now() -> float:
    return time.perf_counter()


def _load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _infer_task_slug(dataset_manifest: dict, preferred: Optional[str]) -> str:
    tasks = dataset_manifest.get("tasks", [])
    if not tasks:
        raise ValueError("dataset_manifest.json has no tasks")
    if preferred is not None:
        for t in tasks:
            if str(t.get("task_slug")) == str(preferred):
                return str(preferred)
        raise ValueError(f"--task_slug={preferred!r} not found in dataset_manifest.json")
    # If "mixed" exists, it's usually what we want for the user's dataset.
    for t in tasks:
        if str(t.get("task_slug")) == "mixed":
            return "mixed"
    return str(tasks[0].get("task_slug"))


def _iter_shard_paths(dataset_root: Path, *, task_slug: str, limit_shards: Optional[int]) -> List[Path]:
    shards_dir = dataset_root / task_slug / "shards"
    if not shards_dir.exists():
        raise FileNotFoundError(f"Expected shards dir at: {shards_dir}")
    shards = sorted(shards_dir.glob("shard_*.hdf5"))
    if not shards:
        raise FileNotFoundError(f"No shard_*.hdf5 found under: {shards_dir}")
    if limit_shards is not None:
        shards = shards[: int(limit_shards)]
    return list(shards)


def _is_strictly_increasing(x: np.ndarray) -> bool:
    if x.size <= 1:
        return True
    # allow equality? for alignment we rely on non-decreasing; but strict is nicer
    return bool(np.all(np.diff(x) > 0))


def _align_latest_indices(src_ts: np.ndarray, train_ts: np.ndarray) -> np.ndarray:
    """
    For each t in train_ts, returns i s.t. src_ts[i] is the latest timestamp <= t.
    If t < src_ts[0], returns 0.
    """
    # searchsorted assumes src_ts sorted ascending.
    idx = np.searchsorted(src_ts, train_ts, side="right") - 1
    if idx.dtype != np.int64:
        idx = idx.astype(np.int64, copy=False)
    # Clamp for t < src_ts[0]
    np.maximum(idx, 0, out=idx)
    # Clamp for numerical oddities at the end.
    last = int(src_ts.shape[0] - 1)
    if last >= 0:
        np.minimum(idx, last, out=idx)
    return idx


@dataclass(frozen=True)
class DemoTimestamps:
    demo_key: str
    by_modality: Dict[str, np.ndarray]  # modality_name -> (T,) float64


def _read_timestamps_dataset(
    g: h5py.Group,
    *,
    path: str,
    fallback_paths: Iterable[str] = (),
    allow_missing: bool = False,
) -> Optional[np.ndarray]:
    if path in g:
        return np.asarray(g[path][()], dtype=np.float64)
    for p in fallback_paths:
        if p in g:
            return np.asarray(g[p][()], dtype=np.float64)
    if allow_missing:
        return None
    raise KeyError(f"Missing timestamps dataset: {path} (and fallbacks {list(fallback_paths)})")


def _load_one_demo_timestamps(
    f: h5py.File,
    demo_key: str,
    *,
    cameras: List[str],
) -> DemoTimestamps:
    base = f[f"data/{demo_key}"]
    # For backward compatibility:
    # - unified actions timeline: /data/<demo_key>/timestamps
    # - current schema: /data/<demo_key>/modalities/<mod>/timestamps
    by_mod: Dict[str, np.ndarray] = {}

    by_mod["actions"] = _read_timestamps_dataset(
        base,
        path="modalities/actions/timestamps",
        fallback_paths=("timestamps",),
    )
    by_mod["robot_state"] = _read_timestamps_dataset(
        base,
        path="modalities/robot_state/timestamps",
        fallback_paths=("modalities/actions/timestamps", "timestamps"),
    )
    by_mod["env_state"] = _read_timestamps_dataset(
        base,
        path="modalities/env_state/timestamps",
        fallback_paths=("modalities/actions/timestamps", "timestamps"),
    )
    for cam in cameras:
        by_mod[f"images/{cam}"] = _read_timestamps_dataset(
            base,
            path=f"modalities/images/{cam}/timestamps",
            fallback_paths=(),
        )

    return DemoTimestamps(demo_key=str(demo_key), by_modality=by_mod)


def _make_train_grid(ts_by_modality: Dict[str, np.ndarray], *, train_hz: float) -> Optional[np.ndarray]:
    """
    Builds a training time grid [t_start, t_end] where all modalities have at least one sample.
    Returns None if no valid overlap.
    """
    if train_hz <= 0:
        raise ValueError("train_hz must be > 0")
    starts = []
    ends = []
    for _name, ts in ts_by_modality.items():
        ts = np.asarray(ts, dtype=np.float64)
        if ts.size <= 0:
            return None
        starts.append(float(ts[0]))
        ends.append(float(ts[-1]))
    t0 = max(starts)
    t1 = min(ends)
    if not np.isfinite(t0) or not np.isfinite(t1) or (t1 <= t0):
        return None
    dt = 1.0 / float(train_hz)
    # avoid potential floating drift by giving a tiny margin
    train_ts = np.arange(t0, t1 + 1e-12, dt, dtype=np.float64)
    if train_ts.size <= 0:
        return None
    return train_ts


def _sanity_check_alignment(src_ts: np.ndarray, train_ts: np.ndarray, idx: np.ndarray) -> None:
    # src_ts[idx] should be <= train_ts (except numeric eps); and if idx+1 exists it should be > train_ts.
    picked = src_ts[idx]
    if np.any(picked > (train_ts + 1e-9)):
        bad = int(np.argmax(picked > (train_ts + 1e-9)))
        raise AssertionError(
            f"alignment violated: picked_ts={picked[bad]} > train_ts={train_ts[bad]} at k={bad}"
        )
    nxt = idx + 1
    ok = nxt < src_ts.shape[0]
    if np.any(ok):
        nxt_ts = src_ts[nxt[ok]]
        if np.any(nxt_ts <= (train_ts[ok] + 1e-9)):
            bad2 = int(np.argmax(nxt_ts <= (train_ts[ok] + 1e-9)))
            raise AssertionError("alignment violated: next_ts <= train_ts for some indices")


def benchmark_alignment(
    demos: List[DemoTimestamps],
    *,
    train_hz: float,
    warmup: int,
    repeats: int,
    sanity_checks: int,
) -> None:
    # Pre-build train grids per demo (not included in the alignment timing).
    grids: List[Tuple[DemoTimestamps, np.ndarray]] = []
    for d in demos:
        grid = _make_train_grid(d.by_modality, train_hz=float(train_hz))
        if grid is None:
            continue
        grids.append((d, grid))
    if not grids:
        raise RuntimeError("No demos had an overlapping timestamp window across modalities")

    # Optional sanity checks on a few samples.
    for i in range(min(int(sanity_checks), len(grids))):
        d, train_ts = grids[i]
        for name, src_ts in d.by_modality.items():
            if not _is_strictly_increasing(src_ts):
                raise AssertionError(f"{d.demo_key} modality={name}: timestamps not strictly increasing")
            idx = _align_latest_indices(src_ts, train_ts)
            _sanity_check_alignment(src_ts, train_ts, idx)

    # Warmup to stabilize caches/JIT paths.
    for _ in range(int(warmup)):
        for d, train_ts in grids:
            for _name, src_ts in d.by_modality.items():
                _ = _align_latest_indices(src_ts, train_ts)

    # Timed benchmark (alignment only).
    total_train_steps = 0
    total_queries = 0
    modality_count = len(grids[0][0].by_modality)
    for _d, train_ts in grids:
        total_train_steps += int(train_ts.shape[0])
    total_queries = int(total_train_steps) * int(modality_count)

    times: List[float] = []
    for _ in range(int(repeats)):
        t0 = _now()
        for d, train_ts in grids:
            for _name, src_ts in d.by_modality.items():
                _ = _align_latest_indices(src_ts, train_ts)
        t1 = _now()
        times.append(float(t1 - t0))

    arr = np.asarray(times, dtype=np.float64)
    p50 = float(np.percentile(arr, 50))
    p95 = float(np.percentile(arr, 95))
    mean = float(arr.mean())
    best = float(arr.min())

    # Throughput numbers (higher is better).
    qps = float(total_queries) / mean
    steps_per_s = float(total_train_steps) / mean

    print("\n" + "=" * 80)
    print("Timestamp aligner speed (latest-sample @ training timestep)")
    print("=" * 80)
    print(f"  demos_used: {len(grids)}")
    print(f"  modalities_per_demo: {modality_count} ({', '.join(grids[0][0].by_modality.keys())})")
    print(f"  train_hz: {float(train_hz):.3f}")
    print(f"  total_train_steps: {total_train_steps}")
    print(f"  total_queries (steps * modalities): {total_queries}")
    print("")
    print(
        "  alignment_time_s: "
        f"p50={p50:.6f}  p95={p95:.6f}  mean={mean:.6f}  best={best:.6f}  (repeats={int(repeats)})"
    )
    print(f"  throughput: {steps_per_s:,.0f} train_steps/s  |  {qps:,.0f} modality-queries/s")


def _fmt_s_stats(values_s: List[float]) -> str:
    if not values_s:
        return "n/a"
    a = np.asarray(values_s, dtype=np.float64)
    return (
        f"p50={np.percentile(a, 50):.6f}s  "
        f"p95={np.percentile(a, 95):.6f}s  "
        f"mean={a.mean():.6f}s  "
        f"max={a.max():.6f}s"
    )


def _fmt_ms_stats(values_s: List[float]) -> str:
    if not values_s:
        return "n/a"
    a = np.asarray(values_s, dtype=np.float64) * 1000.0
    return (
        f"p50={np.percentile(a, 50):.3f}ms  "
        f"p95={np.percentile(a, 95):.3f}ms  "
        f"mean={a.mean():.3f}ms  "
        f"max={a.max():.3f}ms"
    )


def benchmark_end2end(
    *,
    data_dir: str,
    task_slug: str,
    cameras: List[str],
    limit_shards: int,
    train_hz: float,
    horizon: int,
    num_samples: int,
    seed: int,
    sanity_checks: int,
) -> None:
    """
    End-to-end benchmark that includes:
    - loading shards into RAM (numeric HDF5 + MP4 decode)
    - reading per-modality timestamps from shard HDF5
    - per-sample alignment + gathering (actions/robot/env/images) using aligned indices
    """
    # Import from the training dataset implementation so we benchmark the same decode path.
    import random

    import torch
    from policies.datasets.robot_dataset import _load_shard_into_ram, load_shard_metas_from_manifests
    from policies.datasets.schema import TimestampSchema

    dataset_root = Path(data_dir)
    metas = load_shard_metas_from_manifests(str(dataset_root))
    metas = [m for m in metas if str(m.task_slug) == str(task_slug)]
    if not metas:
        raise RuntimeError(f"No shard metas found for task_slug={task_slug!r} under {data_dir}")
    metas = metas[: int(limit_shards)]

    rng = random.Random(int(seed))
    shard_load_times_s: List[float] = []
    ts_read_times_s: List[float] = []

    # Per-sample timings.
    sample_total_s: List[float] = []
    sample_align_s: List[float] = []
    sample_gather_numeric_s: List[float] = []
    sample_gather_images_s: List[float] = []

    # Counters.
    samples_done = 0
    demos_seen = 0
    shards_loaded = 0

    for meta in metas:
        if samples_done >= int(num_samples):
            break

        # Load shard into RAM (this includes MP4 decode + numeric HDF5 load).
        t0 = _now()
        shard = _load_shard_into_ram(
            dataset_root,
            meta,
            horizon=int(horizon),
            cameras=cameras,
            seed=int(rng.randrange(0, 2**31 - 1)),
            schema=TimestampSchema(),
            decode_cameras_in_parallel=True,
            decode_cameras_workers=None,
        )
        t1 = _now()
        shard_load_times_s.append(float(t1 - t0))
        shards_loaded += 1

        # Read per-modality timestamps for demos in this shard (cheap relative to video decode).
        # Keep them in a dict keyed by demo_key so per-sample path is alignment+gather only.
        demo_ts: Dict[str, DemoTimestamps] = {}
        t_ts0 = _now()
        with h5py.File(str(dataset_root / meta.hdf5_rel), "r") as f:
            for d in meta.demos:
                dk = str(d["demo_key"])
                try:
                    demo_ts[dk] = _load_one_demo_timestamps(f, dk, cameras=cameras)
                except Exception:
                    continue
        t_ts1 = _now()
        ts_read_times_s.append(float(t_ts1 - t_ts0))

        # Precompute train grids per demo (not included in per-sample timing).
        grids_by_demo: Dict[str, np.ndarray] = {}
        for dk, dt in demo_ts.items():
            g = _make_train_grid(dt.by_modality, train_hz=float(train_hz))
            if g is None or g.shape[0] < int(horizon):
                continue
            grids_by_demo[dk] = g

        if not grids_by_demo:
            continue

        # Sanity-check a few demos per shard (alignment correctness, timestamp monotonicity).
        if int(sanity_checks) > 0:
            checked = 0
            for dk, train_ts in grids_by_demo.items():
                dt = demo_ts[dk]
                for name, src_ts in dt.by_modality.items():
                    if not _is_strictly_increasing(src_ts):
                        raise AssertionError(f"{dk} modality={name}: timestamps not strictly increasing")
                    idx = _align_latest_indices(src_ts, train_ts[: min(256, int(train_ts.shape[0]))])
                    _sanity_check_alignment(src_ts, train_ts[: idx.shape[0]], idx)
                checked += 1
                if checked >= int(sanity_checks):
                    break

        # Build a list of candidate demos in this shard that have grids.
        candidates: List[Tuple[int, str]] = []
        for demo in shard.demos_by_id:
            dk = str(demo.demo_key)
            if dk in grids_by_demo:
                candidates.append((int(demo.shard_id), dk))

        # Sample windows from this shard until we hit num_samples or run out.
        while samples_done < int(num_samples) and candidates:
            _, dk = candidates[rng.randrange(len(candidates))]
            train_ts = grids_by_demo[dk]
            # choose a random window of length horizon on the train grid
            max_start = int(train_ts.shape[0] - int(horizon))
            if max_start <= 0:
                candidates = [c for c in candidates if c[1] != dk]
                continue
            w0 = int(rng.randrange(0, max_start + 1))
            window = train_ts[w0 : w0 + int(horizon)]

            # Locate the cached demo in this shard.
            cached_demo = None
            for demo in shard.demos_by_id:
                if str(demo.demo_key) == dk:
                    cached_demo = demo
                    break
            if cached_demo is None:
                candidates = [c for c in candidates if c[1] != dk]
                continue

            dt = demo_ts[dk]

            # ---- timed section: align + gather ----
            t_s0 = _now()

            # Alignment
            t_a0 = _now()
            idx_actions = _align_latest_indices(dt.by_modality["actions"], window)
            idx_robot = _align_latest_indices(dt.by_modality["robot_state"], window)
            idx_env = _align_latest_indices(dt.by_modality["env_state"], window)
            idx_img: Dict[str, np.ndarray] = {}
            for cam in cameras:
                idx_img[cam] = _align_latest_indices(dt.by_modality[f"images/{cam}"], window)
            t_a1 = _now()

            # Gather numeric (simulate training tensors)
            t_gn0 = _now()
            actions = torch.from_numpy(cached_demo.actions[idx_actions])
            robot = torch.from_numpy(cached_demo.robot_state[idx_robot])
            env = torch.from_numpy(cached_demo.env_state[idx_env])
            # Force cheap reductions so the work isn't optimized away by Python dead-code elimination patterns.
            _ = float(actions.sum().item() + robot.sum().item() + env.sum().item())
            t_gn1 = _now()

            # Gather images (use decoded shard frames + segment base)
            t_gi0 = _now()
            for cam in cameras:
                base = int(cached_demo.image_base[cam])
                frames = shard.video_frames[cam][base + idx_img[cam]]  # (H, H, W, 3) uint8
                # mimic dataset output shape (H, 3, H, W) uint8
                img_t = torch.from_numpy(frames).permute(0, 3, 1, 2).to(torch.uint8)
                _ = int(img_t.numel())  # keep it "used"
            t_gi1 = _now()

            t_s1 = _now()

            sample_total_s.append(float(t_s1 - t_s0))
            sample_align_s.append(float(t_a1 - t_a0))
            sample_gather_numeric_s.append(float(t_gn1 - t_gn0))
            sample_gather_images_s.append(float(t_gi1 - t_gi0))

            samples_done += 1
            demos_seen += 1

    if samples_done <= 0:
        raise RuntimeError("No samples produced for end2end benchmark (try increasing --limit_shards or --num_samples).")

    # Report
    print("\n" + "=" * 80)
    print("Timestamp aligner end-to-end benchmark (includes videos)")
    print("=" * 80)
    print(f"  dataset_root: {data_dir}")
    print(f"  task_slug: {task_slug}")
    print(f"  cameras: {cameras}")
    print(f"  train_hz: {float(train_hz):.3f}")
    print(f"  horizon: {int(horizon)} (per-sample window length on training grid)")
    print(f"  limit_shards: {int(limit_shards)}")
    print("")
    print(f"  shards_loaded: {shards_loaded}")
    print(f"  samples_done: {samples_done}")
    print("")
    print("  shard_load_time_s (numeric HDF5 + MP4 decode):")
    print(f"    {_fmt_s_stats(shard_load_times_s)}")
    print("  shard_timestamp_read_time_s (per-modality timestamps only):")
    print(f"    {_fmt_s_stats(ts_read_times_s)}")
    print("")
    print("  per-sample timings (alignment + gather):")
    print(f"    total:         {_fmt_ms_stats(sample_total_s)}")
    print(f"    align_only:    {_fmt_ms_stats(sample_align_s)}")
    print(f"    gather_numeric:{_fmt_ms_stats(sample_gather_numeric_s)}")
    print(f"    gather_images: {_fmt_ms_stats(sample_gather_images_s)}")

    mean_total = float(np.asarray(sample_total_s, dtype=np.float64).mean())
    samples_per_s = float(samples_done) / mean_total
    # Also report "training-steps/sec" represented by these samples.
    train_steps_per_s = float(samples_done * int(horizon)) / mean_total
    print("")
    print(f"  throughput (mean): {samples_per_s:,.1f} samples/s  |  {train_steps_per_s:,.0f} train_steps/s")


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark per-modality timestamp alignment (align-only + end2end).")
    ap.add_argument(
        "--data_dir",
        type=str,
        default="/mnt/ssd1/yixiao/cg/test2/mixed",
        help="Small-files dataset root (contains dataset_manifest.json).",
    )
    ap.add_argument(
        "--task_slug",
        type=str,
        default=None,
        help="Task slug folder to use (defaults to 'mixed' if present, else first task).",
    )
    ap.add_argument("--train_hz", type=float, default=20.0, help="Training sampling frequency (Hz).")
    ap.add_argument("--num_demos", type=int, default=128, help="How many demos to sample for the benchmark.")
    ap.add_argument("--limit_shards", type=int, default=8, help="Limit shards scanned (for faster startup).")
    ap.add_argument(
        "--cameras",
        type=str,
        default="agentview,robot0_eye_in_hand",
        help="Comma-separated camera names for images/<cam> modalities.",
    )
    ap.add_argument(
        "--bench",
        type=str,
        default="all",
        choices=["all", "align_only", "end2end"],
        help="Which benchmark to run.",
    )
    ap.add_argument("--warmup", type=int, default=1, help="Warmup passes (not timed).")
    ap.add_argument("--repeats", type=int, default=5, help="Timed repeats.")
    ap.add_argument(
        "--sanity_checks",
        type=int,
        default=3,
        help="How many demos to sanity-check for alignment correctness (0 disables).",
    )
    ap.add_argument("--horizon", type=int, default=16, help="End2end: training window length per sample.")
    ap.add_argument("--num_samples", type=int, default=1024, help="End2end: number of samples (windows) to time.")
    ap.add_argument("--seed", type=int, default=0, help="End2end: RNG seed.")
    args = ap.parse_args()

    dataset_root = Path(args.data_dir)
    ds_manifest_path = dataset_root / "dataset_manifest.json"
    if not ds_manifest_path.exists():
        raise FileNotFoundError(f"Expected dataset_manifest.json at: {ds_manifest_path}")
    ds_manifest = _load_json(ds_manifest_path)

    task_slug = _infer_task_slug(ds_manifest, preferred=args.task_slug)
    cameras = [c.strip() for c in str(args.cameras).split(",") if c.strip()]
    shard_paths = _iter_shard_paths(dataset_root, task_slug=task_slug, limit_shards=args.limit_shards)

    # Collect demo keys and load timestamps for a subset.
    demos: List[DemoTimestamps] = []
    for shard_path in shard_paths:
        with h5py.File(str(shard_path), "r") as f:
            data = f.get("data", None)
            if data is None:
                continue
            demo_keys = list(data.keys())
            # Stable but not necessarily random; good enough for a benchmark.
            for demo_key in demo_keys:
                try:
                    demos.append(_load_one_demo_timestamps(f, demo_key, cameras=cameras))
                except Exception:
                    # Some demos may be missing modalities; skip to keep the benchmark simple.
                    continue
                if len(demos) >= int(args.num_demos):
                    break
        if len(demos) >= int(args.num_demos):
            break

    if not demos:
        raise RuntimeError("No demos loaded; check dataset paths and timestamp datasets.")

    print("=" * 80)
    print("Timestamp alignment benchmark")
    print("=" * 80)
    print(f"  dataset_root: {dataset_root}")
    print(f"  task_slug: {task_slug}")
    print(f"  shards_scanned: {len(shard_paths)}")
    print(f"  demos_loaded: {len(demos)}")
    print(f"  cameras: {cameras}")

    if args.bench in ("all", "align_only"):
        benchmark_alignment(
            demos,
            train_hz=float(args.train_hz),
            warmup=int(args.warmup),
            repeats=int(args.repeats),
            sanity_checks=int(args.sanity_checks),
        )

    if args.bench in ("all", "end2end"):
        # For end2end we use shard metas + the same shard loading/decoding path as RobotDataset.
        benchmark_end2end(
            data_dir=str(dataset_root),
            task_slug=str(task_slug),
            cameras=cameras,
            limit_shards=int(args.limit_shards),
            train_hz=float(args.train_hz),
            horizon=int(args.horizon),
            num_samples=int(args.num_samples),
            seed=int(args.seed),
            sanity_checks=int(args.sanity_checks),
        )


if __name__ == "__main__":
    main()

