#!/usr/bin/env python

"""Conditional low-dim trajectory test using MultiModalPolicyHead."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import torch

from policies.algorithms.flow_matching import FlowMatchingConfig
from policies.testing.flow_matching.framework import ExperimentConfig, FlowMatchingExperiment
from policies.testing.flow_matching.tasks.conditional_trajectory_2d import (
    ConditionalTrajectory2DTask,
    build_conditional_policy_head,
)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", type=str, default="")
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="")
    p.add_argument("--num_inference_steps", type=int, default=50)
    p.add_argument("--viz_every", type=int, default=400)
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--n_viz_samples", type=int, default=2048)
    args = p.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out_dir) if args.out_dir else Path("runs") / "flow_matching" / "cond_traj2d" / stamp

    task = ConditionalTrajectory2DTask(horizon=32, n_classes=4)
    model = build_conditional_policy_head(horizon=task.horizon, n_classes=task.n_classes)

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
        n_viz_samples=int(args.n_viz_samples),
        flow=flow_cfg,
    )

    exp = FlowMatchingExperiment(task=task, vector_field_net=model, config=cfg, device=device)
    ckpt_path = exp.train()
    print(f"saved: {ckpt_path}")
    print(f"outputs: {out_dir}")


if __name__ == "__main__":
    main()

