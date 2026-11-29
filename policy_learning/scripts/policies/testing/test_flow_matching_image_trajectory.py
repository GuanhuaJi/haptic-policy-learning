#!/usr/bin/env python

"""Image-conditioned trajectory test using DinoImageEncoder + fusion + FiLMConvPolicyHead."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import torch

from policies.algorithms.flow_matching import FlowMatchingConfig
from policies.testing.flow_matching.framework import ExperimentConfig, FlowMatchingExperiment
from policies.testing.flow_matching.tasks.image_to_trajectory_dino_fusion import (
    DinoFusionImageToTrajectoryTask,
    DinoFusionVectorField,
)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", type=str, default="")
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="")
    p.add_argument("--num_inference_steps", type=int, default=25)
    p.add_argument("--viz_every", type=int, default=200)
    p.add_argument("--log_every", type=int, default=20)
    p.add_argument("--freeze_backbone", action="store_true")
    args = p.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out_dir) if args.out_dir else Path("runs") / "flow_matching" / "img_traj_dino_fusion" / stamp

    task = DinoFusionImageToTrajectoryTask(horizon=32, num_query_tokens=4, pooled_dim=64, image_size=32)
    model = DinoFusionVectorField(
        horizon=task.horizon,
        num_query_tokens=task.num_query_tokens,
        pooled_dim=task.pooled_dim,
        dino_model_size="small",
        freeze_backbone=bool(args.freeze_backbone),
    )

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
        n_viz_samples=64,
        flow=flow_cfg,
    )

    exp = FlowMatchingExperiment(task=task, vector_field_net=model, config=cfg, device=device)
    ckpt_path = exp.train()
    print(f"saved: {ckpt_path}")
    print(f"outputs: {out_dir}")


if __name__ == "__main__":
    main()

