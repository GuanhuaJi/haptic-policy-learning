#!/usr/bin/env python
"""
Test and visualize RobotDataset.

Tests:
1. Dataset loading speed
2. Batch diversity (are tasks mixed?)
3. Sample visualization
4. Memory usage

Usage:
    python scripts/policies/test_robot_dataset.py --data_dir dataset/cg --num_samples 100
"""

import argparse
import time
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import torch
from collections import Counter, defaultdict

from policies.datasets.robot_dataset import RobotDataset, create_robot_dataloader
from policies.training.robot_processor import RobotProcessor


def test_loading_speed(dataloader, processor, num_batches=50, fake_train_sleep_ms: float = 0.0):
    """Test data loading throughput and batch latency.

    We report:
    - **Batch latency**: time to get one batch (p50/p95/mean/max)
    - **Fetch vs processing** (optional): DataLoader `next(it)` time vs `processor(batch)` time
    - **Throughput**: samples/sec
    """
    print("\n" + "="*80)
    print("TEST 1: Loading Speed")
    print("="*80)
    
    batch_latencies = []
    fetch_latencies = []
    proc_latencies = []
    samples_seen = 0
    
    it = iter(dataloader)
    start = time.time()
    for i in range(num_batches):
        t0 = time.time()

        # Time fetch separately from processing.
        t_fetch0 = time.time()
        batch = next(it)
        t_fetch1 = time.time()

        t_proc0 = time.time()
        batch = processor(batch)
        t_proc1 = time.time()

        # Simulate model update time in the main process (gives workers time to preload next shard).
        if fake_train_sleep_ms and fake_train_sleep_ms > 0:
            time.sleep(float(fake_train_sleep_ms) / 1000.0)

        t1 = time.time()

        fetch_latencies.append(t_fetch1 - t_fetch0)
        proc_latencies.append(t_proc1 - t_proc0)
        batch_latencies.append(t1 - t0)

        samples_seen += len(batch["actions"])

        if i % 10 == 0:
            throughput = samples_seen / (time.time() - start)
            # Metrics:
            # - fetch: time spent waiting for the DataLoader to yield the next batch (`batch = next(it)`).
            #          This includes worker-side dataset work (HDF5 reads, caching), collation, and IPC.
            # - proc:  time spent in `RobotProcessor(batch)` (CPU normalization for actions/state/env_state).
            # - batch: end-to-end time for this loop iteration ≈ fetch + proc (+ tiny Python overhead).
            print(
                f"  Batch {i:3d}: "
                f"batch {batch_latencies[-1]*1000:.1f} ms | "
                f"fetch {fetch_latencies[-1]*1000:.1f} ms | "
                f"proc {proc_latencies[-1]*1000:.1f} ms | "
                f"{throughput:.1f} samples/sec"
            )
    
    total_time = time.time() - start
    avg_throughput = samples_seen / total_time
    
    def _ms_stats(x: list[float]) -> str:
        if not x:
            return "n/a"
        a = np.array(x, dtype=np.float64) * 1000.0
        return (
            f"p50={np.percentile(a, 50):.1f}ms "
            f"p95={np.percentile(a, 95):.1f}ms "
            f"mean={a.mean():.1f}ms "
            f"max={a.max():.1f}ms"
        )

    print(f"\nResults:")
    print(f"  Total samples: {samples_seen}")
    print(f"  Total time: {total_time:.2f}s")
    print(f"  Batch latency: {_ms_stats(batch_latencies)}")
    print(f"    - fetch(next): {_ms_stats(fetch_latencies)}")
    print(f"    - processor:   {_ms_stats(proc_latencies)}")
    print(f"  Average throughput: {avg_throughput:.1f} samples/sec")
    
    return avg_throughput


def test_timestamp_sampler(dataloader, train_hz: float, num_batches: int = 100, eps: float = 5e-3):
    """
    Validate timestamp-aligned sampling and report speed.

    Expectations when `RobotDataset(train_hz=...)` is enabled:
    - batch contains `timestamps` of shape (B, horizon) float64
    - for each sample, consecutive `timestamps` are spaced by ~1/train_hz
    - batch contains `train_idx` (per-sample integer index on the train grid)
    - observation timestamps are <= the corresponding train timestep (latest <= t rule)
    """
    print("\n" + "=" * 80)
    print("TEST: Timestamp Sampler (correctness + speed)")
    print("=" * 80)
    print(f"Train Hz: {float(train_hz):.3f} (dt={1.0/float(train_hz):.6f}s)")
    print(f"Batches: {int(num_batches)}")

    it = iter(dataloader)
    fetch_latencies = []
    samples_seen = 0

    dt_expected = 1.0 / float(train_hz)

    t_start = time.time()
    for i in range(int(num_batches)):
        t0 = time.time()
        batch = next(it)
        t1 = time.time()

        fetch_latencies.append(t1 - t0)
        B = int(batch["actions"].shape[0])
        samples_seen += B

        # Quick correctness checks on the first few batches only (avoid slowing the benchmark).
        if i < 3:
            assert "timestamps" in batch, "Expected `timestamps` in batch (set return_timestamps=True)"
            assert "train_idx" in batch, "Expected `train_idx` in batch when alignment enabled"

            ts = batch["timestamps"].detach().cpu().numpy()  # (B, H)
            if ts.ndim != 2:
                raise AssertionError(f"Expected timestamps to have shape (B, H), got {ts.shape}")
            if ts.shape[1] < 2:
                raise AssertionError("Need horizon>=2 to validate dt spacing")

            # Spacing check on a few samples.
            dts = ts[: min(8, ts.shape[0]), 1:] - ts[: min(8, ts.shape[0]), :-1]
            max_err = float(np.max(np.abs(dts - dt_expected)))
            if max_err > float(eps):
                raise AssertionError(
                    f"Timestamp grid spacing mismatch: max_err={max_err:.6f}s > eps={eps:.6f}s "
                    f"(expected dt={dt_expected:.6f}s)"
                )

            # Latest-sample rule check for observation timestamps (scalar per sample).
            # We compare against the first train timestep in the horizon.
            t0_train = ts[:, 0]
            rts = batch["observations"]["robot_state_timestamps"].detach().cpu().numpy().reshape(-1)
            ets = batch["observations"]["env_state_timestamps"].detach().cpu().numpy().reshape(-1)
            if np.any(rts > t0_train + 1e-6):
                j = int(np.argmax(rts > t0_train + 1e-6))
                raise AssertionError(f"robot_state_timestamps > train_t0 at sample {j}: {rts[j]} > {t0_train[j]}")
            if np.any(ets > t0_train + 1e-6):
                j = int(np.argmax(ets > t0_train + 1e-6))
                raise AssertionError(f"env_state_timestamps > train_t0 at sample {j}: {ets[j]} > {t0_train[j]}")

        if i % 10 == 0:
            throughput = samples_seen / max(1e-9, (time.time() - t_start))
            print(f"  Batch {i:3d}: fetch {fetch_latencies[-1]*1000:.1f} ms | {throughput:.1f} samples/sec")

    total_s = time.time() - t_start
    avg_throughput = samples_seen / max(1e-9, total_s)

    def _ms_stats(x: list[float]) -> str:
        if not x:
            return "n/a"
        a = np.array(x, dtype=np.float64) * 1000.0
        return (
            f"p50={np.percentile(a, 50):.1f}ms "
            f"p95={np.percentile(a, 95):.1f}ms "
            f"mean={a.mean():.1f}ms "
            f"max={a.max():.1f}ms"
        )

    print("\nResults:")
    print(f"  Total samples: {samples_seen}")
    print(f"  Total time: {total_s:.2f}s")
    print(f"  Fetch latency(next): {_ms_stats(fetch_latencies)}")
    print(f"  Average throughput: {avg_throughput:.1f} samples/sec")

    return avg_throughput


def test_batch_diversity(dataloader, processor, num_batches=20):
    """Check if batches contain diverse tasks."""
    print("\n" + "="*80)
    print("TEST 2: Batch Diversity")
    print("="*80)
    
    task_counts = Counter()
    demo_counts = Counter()
    task_per_batch = []
    
    for i, batch in enumerate(dataloader):
        if i >= num_batches:
            break
        
        # Note: processor not needed for diversity check (just metadata)
        tasks = batch['task']
        demos = batch['demo_idx'].tolist()
        
        # Count tasks and demos
        batch_tasks = set(tasks)
        task_per_batch.append(len(batch_tasks))
        
        for task in tasks:
            task_counts[task] += 1
        for demo in demos:
            demo_counts[demo] += 1
    
    print(f"\nTask distribution across {num_batches} batches:")
    for task, count in sorted(task_counts.items()):
        print(f"  {task}: {count} samples")
    
    print(f"\nBatch diversity:")
    print(f"  Average tasks per batch: {np.mean(task_per_batch):.1f}")
    print(f"  Unique demos seen: {len(demo_counts)}")
    
    return task_counts


def test_sample_consistency(dataloader, processor):
    """Check sample structure and values."""
    print("\n" + "="*80)
    print("TEST 3: Sample Consistency")
    print("="*80)
    
    batch = next(iter(dataloader))
    
    # Apply processing (normalization)
    batch = processor(batch)
    
    print(f"\nBatch structure:")
    print(f"  Batch size: {len(batch['actions'])}")
    print(f"  Actions shape: {batch['actions'].shape}")
    print(f"  Robot state shape: {batch['observations']['state'].shape}")
    print(f"  Env state shape: {batch['observations']['env_state'].shape}")
    
    if 'images' in batch['observations']:
        for cam, img in batch['observations']['images'].items():
            print(f"  Image '{cam}' shape: {img.shape}")
    
    print(f"\nValue ranges (after normalization):")
    actions = batch['actions']
    state = batch['observations']['state']
    print(f"  Actions:")
    print(f"    Range: [{actions.min():.3f}, {actions.max():.3f}]")
    print(f"    Mean: {actions.mean():.3f}, Std: {actions.std():.3f}")
    print(f"  Robot state:")
    print(f"    Range: [{state.min():.3f}, {state.max():.3f}]")
    print(f"    Mean: {state.mean():.3f}, Std: {state.std():.3f}")
    
    return batch


def visualize_samples(dataloader, processor, save_dir='results/dataset_viz', num_samples=12):
    """Visualize samples from dataset."""
    print("\n" + "="*80)
    print("TEST 4: Sample Visualization")
    print("="*80)
    
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # Collect samples
    samples = []
    for batch in dataloader:
        # Apply processing (normalization)
        batch = processor(batch)
        
        for i in range(len(batch['actions'])):
            sample = {
                'task': batch['task'][i],
                'actions': batch['actions'][i].numpy(),
                'state': batch['observations']['state'][i].numpy(),
            }
            
            if 'images' in batch['observations']:
                sample['images'] = {
                    cam: img[i].permute(1, 2, 0).numpy()
                    for cam, img in batch['observations']['images'].items()
                }
            
            samples.append(sample)
            
            if len(samples) >= num_samples:
                break
        
        if len(samples) >= num_samples:
            break
    
    # Visualize
    n_samples = len(samples)
    cameras = list(samples[0].get('images', {}).keys())
    n_cams = len(cameras)
    
    if n_cams > 0:
        # Image mode: show images + action trajectory
        fig, axes = plt.subplots(n_samples, n_cams + 1, figsize=(4 * (n_cams + 1), 3 * n_samples))
        if n_samples == 1:
            axes = axes.reshape(1, -1)
        
        for i, sample in enumerate(samples):
            # Show images
            for j, cam in enumerate(cameras):
                ax = axes[i, j]
                img = sample['images'][cam]
                ax.imshow(img)
                if i == 0:
                    ax.set_title(f'{cam}', fontsize=10, fontweight='bold')
                ax.set_ylabel(f"{sample['task']}", fontsize=8)
                ax.axis('off')
            
            # Show action trajectory (action chunk over horizon)
            ax = axes[i, -1]
            actions = sample['actions']  # (horizon, action_dim)
            
            # Plot first 6 dims or all if fewer
            n_dims_to_plot = min(6, actions.shape[1])
            colors = ['r', 'g', 'b', 'orange', 'purple', 'brown']
            labels = ['x', 'y', 'z', 'rx', 'ry', 'rz', 'gripper']
            
            for dim in range(n_dims_to_plot):
                ax.plot(actions[:, dim], 
                       color=colors[dim % len(colors)],
                       label=labels[dim] if dim < len(labels) else f'd{dim}',
                       linewidth=1.5, alpha=0.8)
            
            if i == 0:
                ax.set_title(f'Action Chunk\n(H={actions.shape[0]}, D={actions.shape[1]})', 
                           fontsize=9, fontweight='bold')
            ax.set_xlabel('Horizon step', fontsize=8)
            ax.set_ylabel('Normalized value', fontsize=8)
            ax.legend(fontsize=6, ncol=2)
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        save_path = save_dir / 'samples_image.png'
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Saved: {save_path}")
        plt.close()
    
    else:
        # State mode: show action trajectories only
        fig, axes = plt.subplots(4, 3, figsize=(15, 12))
        axes = axes.flatten()
        
        for i, sample in enumerate(samples[:12]):
            ax = axes[i]
            actions = sample['actions']
            
            # Plot all action dims
            for dim in range(actions.shape[1]):
                ax.plot(actions[:, dim], label=f'd{dim}', alpha=0.7)
            
            ax.set_title(f"{sample['task']}", fontsize=9)
            ax.set_xlabel('Timestep', fontsize=8)
            ax.set_ylabel('Value', fontsize=8)
            ax.legend(fontsize=6, ncol=2)
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        save_path = save_dir / 'samples_state.png'
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  Saved: {save_path}")
        plt.close()


def test_task_distribution(dataloader, num_samples=1000):
    """Test task distribution across samples."""
    print("\n" + "="*80)
    print("TEST 5: Task Distribution")
    print("="*80)
    
    task_sequence = []
    
    for batch in dataloader:
        task_sequence.extend(batch['task'])
        
        if len(task_sequence) >= num_samples:
            break
    
    task_sequence = task_sequence[:num_samples]
    
    # Count tasks
    from collections import Counter
    task_counts = Counter(task_sequence)
    
    print(f"\nTask distribution ({num_samples} samples):")
    total = sum(task_counts.values())
    for task, count in sorted(task_counts.items()):
        percentage = 100 * count / total
        print(f"  {task}: {count} ({percentage:.1f}%)")
    
    print(f"\nBalance check:")
    expected_per_task = total / len(task_counts)
    max_deviation = max(abs(count - expected_per_task) for count in task_counts.values())
    print(f"  Expected per task: {expected_per_task:.1f}")
    print(f"  Max deviation: {max_deviation:.1f} ({100*max_deviation/expected_per_task:.1f}%)")
    
    if max_deviation / expected_per_task < 0.2:
        print("  ✓ Well balanced!")
    else:
        print("  ⚠ Some imbalance detected")


def main(args):
    # Small-files dataset discovery is automatic via <data_dir>/dataset_manifest.json
    task_files = None
    
    print("="*80)
    print("Robot Dataset Test Suite")
    print("="*80)
    print(f"Data directory: {args.data_dir}")
    print(f"Tasks: (auto-discovered from dataset_manifest.json)")
    print(f"Mode: {args.mode}")
    print(f"Batch size: {args.batch_size}")
    print(f"Workers: {args.num_workers}")
    print(f"Normalization: {args.normalization_type}")
    print(f"Cache shards/worker: {args.cache_shards_per_worker}")
    print(f"Refresh fraction: {args.refresh_fraction}")
    print(f"History steps: {args.history_steps}")
    print(f"Debug timing: {args.debug_timing}")
    print(f"Train Hz: {args.train_hz}")
    print(f"Alignment cache dir:  {getattr(args, 'alignment_cache_dir', None)}")
    
    # Create processor (handles normalization)
    processor = RobotProcessor(
        data_dir=args.data_dir,
        task_files=task_files,
        normalization_type=args.normalization_type,
        normalize_actions=True,
        normalize_states=True,
    )
    
    # Create dataloader (returns raw data)
    dataset_kwargs = dict(
        horizon=args.horizon,
        history_steps=args.history_steps,
        cache_shards_per_worker=args.cache_shards_per_worker,
        refresh_fraction=args.refresh_fraction,
        debug_timing=args.debug_timing,
        train_hz=args.train_hz,
        alignment_cache_dir=args.alignment_cache_dir,
        return_timestamps=(args.test == "sampler"),
        repeat=True,
    )
    if str(args.mode) == "state":
        dataset_kwargs["cameras"] = []

    dataloader = create_robot_dataloader(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        prefetch_factor=args.prefetch_factor,
        **dataset_kwargs,
    )
    
    # Run tests
    if args.test == 'all' or args.test == 'speed':
        test_loading_speed(
            dataloader,
            processor,
            num_batches=args.num_batches,
            fake_train_sleep_ms=args.fake_train_sleep_ms,
        )
    
    if args.test == 'all' or args.test == 'diversity':
        test_batch_diversity(dataloader, processor, num_batches=args.num_batches)
    
    if args.test == 'all' or args.test == 'consistency':
        test_sample_consistency(dataloader, processor)
    
    if args.test == 'all' or args.test == 'visualize':
        visualize_samples(dataloader, processor, num_samples=args.num_samples)
    
    if args.test == 'all' or args.test == 'distribution':
        test_task_distribution(dataloader, num_samples=1000)

    if args.test == 'sampler':
        if args.train_hz is None:
            raise ValueError("--test sampler requires --train_hz")
        test_timestamp_sampler(
            dataloader,
            train_hz=float(args.train_hz),
            num_batches=int(args.num_batches),
        )
    
    print("\n" + "="*80)
    print("All tests completed!")
    print("="*80)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Test robot dataset')
    
    # Dataset
    parser.add_argument('--data_dir', type=str, required=True,
                        help='Small-files dataset root (contains dataset_manifest.json)')
    parser.add_argument('--mode', type=str, default='image',
                        choices=['state', 'image'])
    parser.add_argument('--horizon', type=int, default=16)
    parser.add_argument('--history_steps', type=int, default=0,
                        help='Backward history length (adds *_history tensors), pads on the left with start frame')
    parser.add_argument('--debug_timing', action='store_true',
                        help='Print shard load/evict timing from each DataLoader worker')
    parser.add_argument('--train_hz', type=float, default=None,
                        help='Enable timestamp-based alignment with fixed training frequency (Hz)')
    parser.add_argument(
        "--alignment_cache_dir",
        type=str,
        default=None,
        help="Directory to store alignment cache (default: dataset root).",
    )
    parser.add_argument('--normalization_type', type=str, default='zscore',
                        choices=['zscore', 'minmax'],
                        help='Normalization type: zscore (N(0,1)) or minmax ([0,1])')
    
    # Small-files caching + sampling
    parser.add_argument('--cache_shards_per_worker', type=int, default=2,
                        help='How many shard HDF5+MP4 files to keep in RAM per worker')
    parser.add_argument('--refresh_fraction', type=float, default=0.2,
                        help='After consuming this fraction of available start frames in cache, rotate one shard')
    
    # Dataloader
    parser.add_argument('--batch_size', type=int, default=16,
                        help='Dataloader batch size')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of workers')
    parser.add_argument('--prefetch_factor', type=int, default=4,
                        help='DataLoader prefetch_factor (per worker); higher reduces stalls but uses more RAM')
    
    # Testing
    parser.add_argument('--test', type=str, default='all',
                        choices=['all', 'speed', 'diversity', 'consistency', 
                                'visualize', 'distribution', 'sampler'])
    parser.add_argument('--num_batches', type=int, default=50,
                        help='Batches for speed/diversity tests')
    parser.add_argument('--num_samples', type=int, default=12,
                        help='Samples to visualize')
    parser.add_argument('--fake_train_sleep_ms', type=float, default=0.0,
                        help='Simulate training compute time per batch (ms). Helps test shard prefetch overlap.')
    
    args = parser.parse_args()
    main(args)

