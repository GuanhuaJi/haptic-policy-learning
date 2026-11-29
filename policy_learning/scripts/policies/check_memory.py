#!/usr/bin/env python
"""
Check memory usage and HDF5 file handle status.

Usage:
    python check_memory.py --data_dir dataset/cg
"""

import argparse
import psutil
import os
import sys
import gc
from pathlib import Path


def get_process_memory():
    """Get current process memory usage in MB."""
    process = psutil.Process(os.getpid())
    mem_info = process.memory_info()
    return {
        'rss': mem_info.rss / 1024 / 1024,  # Resident Set Size (actual RAM)
        'vms': mem_info.vms / 1024 / 1024,  # Virtual Memory Size
    }


def get_open_files():
    """Get list of open files for current process."""
    process = psutil.Process(os.getpid())
    try:
        open_files = process.open_files()
        hdf5_files = [f for f in open_files if f.path.endswith('.hdf5')]
        return hdf5_files
    except:
        return []


def test_memory_lifecycle(data_dir):
    """Test memory usage throughout the data loading lifecycle."""
    print("="*80)
    print("Memory Lifecycle Test")
    print("="*80)
    
    import threading
    print(f"Active threads at start: {threading.active_count()}")
    
    # 1. Baseline
    mem = get_process_memory()
    print(f"\n1. Baseline (imports only)")
    print(f"   RSS: {mem['rss']:.1f} MB")
    print(f"   Open HDF5 files: {len(get_open_files())}")
    
    # 2. Create processor (computes stats)
    print(f"\n2. Creating processor (computing stats from ALL demos)...")
    from policies.training.robot_processor import RobotProcessor
    from policies.datasets.robot_dataset import create_robot_dataloader
    
    mem_before = get_process_memory()
    processor = RobotProcessor(
        data_dir=data_dir,
        normalization_type='zscore',
    )
    mem_after = get_process_memory()
    
    print(f"   RSS: {mem_after['rss']:.1f} MB (+{mem_after['rss'] - mem_before['rss']:.1f} MB)")
    gc.collect()  # Force garbage collection
    print(f"   Open HDF5 files: {len(get_open_files())}")
    
    # 3. Create dataloader
    print(f"\n3. Creating dataloader...")
    
    mem_before = get_process_memory()
    dataloader = create_robot_dataloader(
        data_dir=data_dir,
        batch_size=16,
        num_workers=0,  # Single process for memory tracking
        demos_per_batch=30,
    )
    mem_after = get_process_memory()
    
    print(f"   RSS: {mem_after['rss']:.1f} MB (+{mem_after['rss'] - mem_before['rss']:.1f} MB)")
    print(f"   Open HDF5 files: {len(get_open_files())}")
    
    # 4. Load first batch
    print(f"\n4. Loading first batch...")
    mem_before = get_process_memory()
    
    # Create iterator and load first batch
    dataloader_iter = iter(dataloader)
    batch = next(dataloader_iter)
    
    mem_after = get_process_memory()
    
    print(f"   RSS: {mem_after['rss']:.1f} MB (+{mem_after['rss'] - mem_before['rss']:.1f} MB)")
    gc.collect()  # Force garbage collection
    print(f"   Open HDF5 files: {len(get_open_files())}")
    print(f"   Batch size: {len(batch['actions'])}")
    print(f"   Active threads: {threading.active_count()}")
    
    # 5. Apply processor
    print(f"\n5. Applying processor (normalization)...")
    mem_before = get_process_memory()
    batch = processor(batch)
    mem_after = get_process_memory()
    
    print(f"   RSS: {mem_after['rss']:.1f} MB (+{mem_after['rss'] - mem_before['rss']:.1f} MB)")
    gc.collect()  # Force garbage collection
    print(f"   Open HDF5 files: {len(get_open_files())}")
    
    # 6. Load multiple batches
    print(f"\n6. Loading 10 batches...")
    mem_before = get_process_memory()
    try:
        for i in range(9):  # 10 total (including first)
            batch = next(dataloader_iter)
            batch = processor(batch)
    finally:
        # Explicitly close the iterator to trigger cleanup
        if hasattr(dataloader_iter, 'close'):
            dataloader_iter.close()
    
    mem_after = get_process_memory()
    
    print(f"   RSS: {mem_after['rss']:.1f} MB (+{mem_after['rss'] - mem_before['rss']:.1f} MB)")
    
    # Clean up iterator explicitly
    del dataloader_iter
    gc.collect()  # Force garbage collection
    print(f"   Open HDF5 files: {len(get_open_files())}")
    
    # 7. Final check
    print(f"\n7. Final memory state")
    
    # Delete all references and force cleanup
    try:
        del batch
    except:
        pass
    
    # Explicitly clean up dataloader workers
    if hasattr(dataloader, '_iterator') and dataloader._iterator is not None:
        try:
            del dataloader._iterator
        except:
            pass
    
    try:
        del dataloader
    except:
        pass
    try:
        del processor
    except:
        pass
    
    gc.collect()  # Aggressive cleanup
    
    # Give threads time to terminate
    import time
    time.sleep(1.0)  # Increased timeout
    
    # Force multiple GC cycles to ensure cleanup
    for _ in range(3):
        gc.collect()
        time.sleep(0.2)
    
    mem = get_process_memory()
    open_files = get_open_files()
    print(f"   RSS: {mem['rss']:.1f} MB")
    print(f"   Open HDF5 files: {len(open_files)}")
    print(f"   Active threads: {threading.active_count()}")
    
    if open_files:
        print(f"\n   WARNING: HDF5 files still open:")
        for f in open_files:
            print(f"     - {f.path}")
    else:
        print(f"\n   ✓ All HDF5 files properly closed!")
    
    print("\n" + "="*80)
    print("Summary")
    print("="*80)
    print(f"Peak RSS: {mem['rss']:.1f} MB")
    print(f"Open HDF5 handles: {len(open_files)} (should be 0)")
    print(f"Active threads: {threading.active_count()} (should be 1)")
    
    # Final cleanup - wait for all daemon threads
    print("\nWaiting for threads to terminate...")
    time.sleep(0.5)
    final_thread_count = threading.active_count()
    print(f"Final thread count: {final_thread_count}")
    
    success = True
    if len(open_files) == 0:
        print("\n✓ PASS: No HDF5 file leaks detected!")
    else:
        print(f"\n✗ FAIL: {len(open_files)} HDF5 file(s) still open!")
        success = False
    
    if final_thread_count <= 1:
        print("✓ PASS: All threads terminated!")
    else:
        print(f"⚠ WARNING: {final_thread_count - 1} thread(s) still active (daemon threads will terminate on exit)")
    
    return success


def main():
    parser = argparse.ArgumentParser(description='Check memory usage')
    parser.add_argument('--data_dir', type=str, required=True,
                        help='Directory containing HDF5 files')
    args = parser.parse_args()
    
    success = test_memory_lifecycle(args.data_dir)


if __name__ == '__main__':
    main()

