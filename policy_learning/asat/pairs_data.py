"""Map-style loader over the fixed (observation, action) pairs of asat/build_pairs.py.

Drop-in replacement for policies.datasets.robot_datasetv2.create_robot_dataloader in RoboPolicy's trainer: same
batch dict (actions / state / force tensors, images {cam: (B, T, 3, H, W) uint8}, task, task_slug, shard_id, demo_key,
demo_idx, frame_idx), samples byte-identical to the online loader (checked by build_pairs + the comparison in its
commit). Only the sampling order differs: train = endless random permutations (seeded), val = one fixed permutation.
No video is decoded during training.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler


class PairsDataset(Dataset):
    def __init__(self, split_dir: str | Path):
        d = Path(split_dir)
        self.meta = json.loads((d / "meta.json").read_text())
        self.arrays = {k: np.load(d / f"{k}.npy", mmap_mode="r") for k in self.meta["arrays"]}
        self.images = {c: np.load(d / f"images_{c}.npy", mmap_mode="r") for c in self.meta["cameras"]}

    def __len__(self) -> int:
        return int(self.meta["n"])

    def __getitem__(self, i: int) -> dict[str, Any]:
        m = self.meta
        out: dict[str, Any] = {k: torch.from_numpy(np.array(v[i])) for k, v in self.arrays.items()}
        out["images"] = {c: torch.from_numpy(np.array(v[i])) for c, v in self.images.items()}
        out.update(task=m["task"][i], task_slug=m["task_slug"][i], shard_id=m["shard_id"][i], demo_key=m["demo_key"][i],
                   demo_idx=m["demo_idx"][i], frame_idx=m["frame_idx"][i])
        return out


class EndlessRandomSampler(Sampler):
    def __init__(self, n: int, seed: int):
        self.n, self.seed = int(n), int(seed)

    def __iter__(self):
        g = torch.Generator().manual_seed(self.seed)
        while True:
            yield from torch.randperm(self.n, generator=g).tolist()


class FixedOrderSampler(Sampler):
    def __init__(self, n: int, seed: int):
        self.order = torch.randperm(int(n), generator=torch.Generator().manual_seed(int(seed))).tolist()

    def __iter__(self):
        return iter(self.order)

    def __len__(self):
        return len(self.order)


def create_pairs_dataloader(*, pairs_root: str | Path, seed: int, batch_size: int = 16, num_workers: int = 2,
                            prefetch_factor: int = 2, split: str = "train", repeat: bool = True, **_ignored) -> DataLoader:
    ds = PairsDataset(Path(pairs_root) / split)
    sampler = EndlessRandomSampler(len(ds), seed) if (split == "train" and repeat) else FixedOrderSampler(len(ds), seed)
    return DataLoader(ds, batch_size=batch_size, sampler=sampler, num_workers=num_workers, pin_memory=True,
                      drop_last=(split == "train"), persistent_workers=(num_workers > 0),
                      prefetch_factor=prefetch_factor if num_workers > 0 else None)
