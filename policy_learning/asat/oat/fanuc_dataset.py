"""OAT dataset adapter (official TrainOATTokWorkspace, hydra `_target_`) serving the FANUC action chunks.

Chunks = runs/asat_reps/<group>/raw.npz (asat/build_fixed_reps.py): every training-loader frame's 16 x 8 chunk,
minmax-normalized to [-1, 1]; train = frames of the 44 training demos, validation = the 6 held-out demos.
Same interface as oat.dataset.zarr_dataset.ZarrDataset: __len__ / __getitem__ -> {'obs': {}, 'action': (H, 8)},
get_validation_dataset(), get_normalizer() (official LinearNormalizer, 'limits' mode, fitted on train entries).
"""
import copy
import os

import numpy as np
import torch

from oat.dataset.base_dataset import BaseDataset
from oat.model.common.normalizer import LinearNormalizer


class FanucChunkDataset(BaseDataset):
    def __init__(self, reps_dir: str, n_action_steps: int = 16):
        super().__init__()
        self.reps_dir = reps_dir
        x = np.load(os.path.join(reps_dir, "raw.npz"))["x"].astype(np.float32)
        self.val_mask = np.load(os.path.join(reps_dir, "index.npz"))["val"].astype(bool)
        assert x.ndim == 3 and x.shape[1] == n_action_steps, x.shape
        self._all = x
        self.chunks = np.ascontiguousarray(x[~self.val_mask])

    def get_validation_dataset(self):
        val_set = copy.copy(self)
        val_set.chunks = np.ascontiguousarray(self._all[self.val_mask])
        return val_set

    def get_normalizer(self, mode='limits', **kwargs):
        normalizer = LinearNormalizer()
        normalizer.fit(data={'action': self.chunks.reshape(-1, self.chunks.shape[-1])},
                       last_n_dims=1, mode=mode, **kwargs)
        return normalizer

    def get_all_actions(self):
        return torch.from_numpy(self.chunks.reshape(-1, self.chunks.shape[-1]))

    def __len__(self):
        return len(self.chunks)

    def __getitem__(self, idx):
        return {'obs': {}, 'action': torch.from_numpy(np.array(self.chunks[idx], dtype=np.float32))}
