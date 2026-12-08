"""Deployment self-test: load each run's checkpoint with AsatPolicyRuntime (what asat/policy_server.py serves), call
predict() like the FANUC client does (480x640 BGR frame histories, 20-step state history, a 64 x 6 force window) and
report the advertised action_dim, output shape / finiteness, decode validity and inference latency (batch 1).
With --real the observation is a real validation frame pair (raw-size frames are not stored, so the 256 x 256 pair is
upsampled to 480 x 640; only a plumbing check, not an accuracy test).
    PYTHONPATH=src python asat/deploy_selftest.py runs/asat_policies/haptic_with_shade/*/seed0
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from policy_runtime import AsatPolicyRuntime  # noqa: E402


def main() -> None:
    runs = [Path(p) for p in sys.argv[1:]]
    rng = np.random.default_rng(0)
    rows = []
    for run in runs:
        if run.suffix == ".pt":                                   # released checkpoint: <name>_ckpt_final.pt + <name>.json
            ckpt, cfg = run, run.with_name(run.name.replace("_ckpt_final.pt", ".json"))
        else:                                                     # training run dir
            ckpt, cfg = run / "checkpoints/ckpt_final.pt", run / "run_config.resolved.json"
        rt = AsatPolicyRuntime(checkpoint=ckpt, config=cfg)
        st = np.array([0.52, 0.025, -0.05, 0, 0, -0.12, 0.99, 0.0, 0.0], np.float32)
        obs = dict(external_bgr=[rng.integers(0, 255, (480, 640, 3), dtype=np.uint8) for _ in range(2)],
                   wrist_bgr=[rng.integers(0, 255, (480, 640, 3), dtype=np.uint8) for _ in range(2)],
                   state=np.repeat(st[None], 20, 0), force_window=rng.normal(0, 1, (64, 6)).astype(np.float32))
        lat = []
        for i in range(13):
            r = rt.predict(**obs)
            if i >= 3:
                lat.append(r["latency_ms"])
        a = np.asarray(r["actions"])
        rows.append(dict(run=str(run), rep=rt.rep, action_dim=rt.action_dim, shape=list(a.shape),
                         finite=bool(np.isfinite(a).all()), decode_valid=r.get("decode_valid"),
                         latency_ms_median=float(np.median(lat)), latency_ms_max=float(np.max(lat)),
                         uses_force=rt.uses_force, n_obs_steps=rt.n_obs_steps, n_image_obs_steps=rt.n_image_obs_steps))
        print(json.dumps(rows[-1]), flush=True)
        del rt
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
