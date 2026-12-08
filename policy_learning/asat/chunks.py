"""Per-frame action chunks of a converted RoboPolicy dataset, exactly as the training loader builds them.

RobotDatasetV2 (src/policies/datasets/robot_datasetv2.py): per demo, sample starts are 0 .. n - 1 - max_future
(max_future = 15 for the 16-step action feature), the chunk is actions[s : s + 16]; no end padding.
RobotProcessor minmax (src/policies/training/robot_processor.py): x01 = (x - min) / (max - min + 1e-6) with min / max
over ALL frames of ALL demos of the dataset (validation included). Token reps use xn = 2 * x01 - 1 in [-1, 1].
Split: the held-out demo keys of tools/lamp_four_conditions_6seeds_training/experiment.json.
ASAT's extended fit reads H + 3 * span steps; steps past the demo end repeat the last action (TrackingSim rule).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GROUP = "haptic_with_shade"
H = 16
# qx, qy (dims 3, 4) are identically 0 in this task (yaw only): token reps encode the 6 ACTIVE dims and the decoded
# chunk is padded back to the 8-D action (qx = qy = 0) only when it is handed to the policy / robot.
ACTIVE = [0, 1, 2, 5, 6, 7]
CONST = [3, 4]


def to_active(x: np.ndarray) -> np.ndarray:
    return np.asarray(x)[..., ACTIVE]


def from_active(y: np.ndarray, normalized: bool = True) -> np.ndarray:
    """(..., 6) -> (..., 8); the constant dims get their value (physical 0; normalized -1 since min = max = 0)."""
    y = np.asarray(y)
    out = np.full(y.shape[:-1] + (8,), -1.0 if normalized else 0.0, dtype=y.dtype)
    out[..., ACTIVE] = y
    return out


def group_spec(group: str = GROUP) -> dict:
    spec = json.loads((ROOT / "tools/lamp_four_conditions_6seeds_training/experiment.json").read_text())
    return next(g for g in spec["groups"] if g["id"] == group)


def load_demos(group: str = GROUP) -> tuple[list[str], list[np.ndarray]]:
    import h5py
    g = group_spec(group)
    task_dir = ROOT / g["data_dir"] / g["task_slug"]
    tm = json.loads((task_dir / "demo_manifest.json").read_text())
    keys, acts = [], []
    for sh in tm["shards"]:
        with h5py.File(task_dir / sh["hdf5"], "r") as f:
            for d in sh["demos"]:
                keys.append(str(d["demo_key"]))
                acts.append(f[f"data/{d['demo_key']}/actions"][:].astype(np.float32))
    return keys, acts


def minmax(acts: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    allv = np.concatenate(acts, 0)
    return allv.min(0), allv.max(0)


def normalize(a: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    return 2.0 * (a - lo) / (hi - lo + 1e-6) - 1.0


def denormalize(xn: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    return (np.asarray(xn) + 1.0) * 0.5 * (hi - lo + 1e-6) + lo


def build(group: str = GROUP, ext: int = 22) -> dict:
    """-> dict(chunks (N, H, 8) xn, ext (N, ext, 8) xn, raw (N, H, 8) physical, demo (N,), start (N,), val (N,) bool,
    keys, lo, hi)."""
    g = group_spec(group)
    keys, acts = load_demos(group)
    lo, hi = minmax(acts)
    val_keys = set(g["val_demo_keys"])
    C, E, R, demo, start, val = [], [], [], [], [], []
    for i, (k, a) in enumerate(zip(keys, acts)):
        n = len(a)
        xn = normalize(a, lo, hi)
        pad = np.concatenate([xn, np.repeat(xn[-1:], ext, 0)], 0)
        for s in range(max(0, n - (H - 1))):
            C.append(xn[s:s + H]); E.append(pad[s:s + ext]); R.append(a[s:s + H])
            demo.append(i); start.append(s); val.append(k in val_keys)
    assert sum(k in val_keys for k in keys) == len(val_keys)
    assert all(np.all(a[:, CONST] == 0) for a in acts) and np.all(lo[CONST] == 0) and np.all(hi[CONST] == 0)
    return dict(chunks=np.stack(C), ext=np.stack(E), raw=np.stack(R), demo=np.array(demo, np.int32),
                start=np.array(start, np.int32), val=np.array(val), keys=keys, lo=lo, hi=hi)


def yaw(q: np.ndarray) -> np.ndarray:
    """Actions store quaternion (qx, qy, qz, qw) in dims 3:7; only yaw varies in this task."""
    return 2.0 * np.arctan2(q[..., 2], q[..., 3])


def errors(pred: np.ndarray, raw: np.ndarray) -> dict:
    """Physical reconstruction errors of decoded chunks (N, H, 8) vs the true chunks."""
    q = pred[..., 3:7] / np.maximum(np.linalg.norm(pred[..., 3:7], axis=-1, keepdims=True), 1e-9)
    dp = np.linalg.norm(pred[..., :3] - raw[..., :3], axis=-1) * 1e3
    dy = np.degrees(np.abs((yaw(q) - yaw(raw[..., 3:7]) + np.pi) % (2 * np.pi) - np.pi))
    g = (pred[..., 7] > 0.5) != (raw[..., 7] > 0.5)
    return dict(pos_rmse_mm=float(np.sqrt((dp ** 2).mean())), pos_max_mm=float(dp.max()),
                yaw_rmse_deg=float(np.sqrt((dy ** 2).mean())), yaw_max_deg=float(dy.max()),
                gripper_err_frac=float(g.mean()))
