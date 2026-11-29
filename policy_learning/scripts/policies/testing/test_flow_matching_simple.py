#!/usr/bin/env python

"""Simple end-to-end sanity check for FlowMatchingAlgorithm (toy 2D).

This is the "first test" to verify the algorithm + training loop works:
- task: 2D Gaussian mixture (no images, no robot data)
- model: small MLP vector field
- outputs: periodic PNG visualizations under out_dir

Run (from repo root):
  source .venv/bin/activate
  python scripts/policies/test_flow_matching_simple.py --steps 2000
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import torch

from policies.algorithms.flow_matching import FlowMatchingConfig
from policies.testing.flow_matching.framework import ExperimentConfig, FlowMatchingExperiment
from policies.testing.flow_matching.tasks.gaussian_mixture_2d import GaussianMixture2DTask, MLPVectorField


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", type=str, default="")
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="")
    p.add_argument("--num_inference_steps", type=int, default=50)
    p.add_argument("--viz_every", type=int, default=200)
    p.add_argument("--log_every", type=int, default=50)
    args = p.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out_dir) if args.out_dir else Path("runs") / "flow_matching" / "gmm2d" / stamp

    task = GaussianMixture2DTask()
    model = MLPVectorField(data_dim=task.data_dim, cond_dim=task.cond_dim, hidden_dim=256, n_layers=3)

    flow_cfg = FlowMatchingConfig(
        path_type="linear",
        scheduler_type="uniform",
        solver_type="euler",
        num_inference_steps=int(args.num_inference_steps),
        time_eps=1e-3,
    )

    cfg = ExperimentConfig(
        out_dir=out_dir,
        seed=int(args.seed),
        steps=int(args.steps),
        batch_size=int(args.batch_size),
        lr=float(args.lr),
        log_every=int(args.log_every),
        viz_every=int(args.viz_every),
        n_viz_samples=4096,
        flow=flow_cfg,
    )

    exp = FlowMatchingExperiment(task=task, vector_field_net=model, config=cfg, device=device)
    ckpt_path = exp.train()
    print(f"saved: {ckpt_path}")
    print(f"outputs: {out_dir}")


if __name__ == "__main__":
    main()

