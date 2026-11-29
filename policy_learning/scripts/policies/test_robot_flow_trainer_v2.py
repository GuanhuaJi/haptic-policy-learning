#!/usr/bin/env python
"""
Entry point for training image-conditioned robot flow policies.

All reusable components live in ``src/policies/training/``.
This script wires: config -> dataset -> processor -> model -> trainer.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.optim as optim

from policies.algorithms.flow_matching import FlowMatchingAlgorithm
from policies.config import load_run_config
from policies.datasets.robot_datasetv2 import create_robot_dataloader
from policies.policies.flow_policy import FlowMatchingAttentionNetwork
from policies.policies.flow_policy_transformer import FlowMatchingTransformerAttentionNetwork
from policies.training.evaluator import RobotFlowEvaluator
from policies.training.input_adapters import ImageInputAdapter
from policies.training.logger import ExperimentLogger
from policies.training.policy_wrapper import RobotFlowPolicyWrapper
from policies.training.robot_processor import RobotProcessor
from policies.training.train_loop import RobotFlowTrainer
from policies.utils.seeding import set_seed


def build_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_steps: int,
    schedule_type: str,
    min_lr_ratio: float,
) -> torch.optim.lr_scheduler.LRScheduler:
    """
    Returns a LambdaLR scheduler with linear warmup then either cosine decay
    or a constant plateau.

    Ramp: step 0 → 0, step warmup_steps → 1.0 (× base lr).
    Cosine: decays from 1.0 down to min_lr_ratio over the remaining steps.
    Constant: stays at 1.0 after warmup.
    """
    def lr_lambda(current_step: int) -> float:
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        if schedule_type == "constant":
            return 1.0
        # cosine decay
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def count_params(model: torch.nn.Module) -> tuple[int, int]:
    """Returns (total_params, trainable_params)."""
    total, learnable = 0, 0
    for p in model.parameters():
        n = int(p.numel())
        total += n
        if p.requires_grad:
            learnable += n
    return total, learnable


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to a RunConfig JSON.",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default="",
        help="Optional checkpoint path to resume from. Use 'latest' for the newest ckpt_step_*.pt in logging.out_dir.",
    )
    return parser


def resolve_resume_checkpoint(resume: str, out_dir: Path) -> Path | None:
    resume = str(resume or "").strip()
    if not resume:
        return None
    if resume.lower() != "latest":
        return Path(resume)

    ckpt_dir = out_dir / "checkpoints"
    candidates = sorted(ckpt_dir.glob("ckpt_step_*.pt"))
    if candidates:
        return candidates[-1]
    final = ckpt_dir / "ckpt_final.pt"
    return final if final.exists() else None


def main() -> None:
    args = build_parser().parse_args()
    cfg = load_run_config(args.config)
    out_dir = Path(cfg.logging.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "run_config.resolved.json").write_text(cfg.to_json(), encoding="utf-8")

    set_seed(cfg.seed, deterministic=bool(cfg.train.deterministic))
    print(f"Seed: {int(cfg.seed)} (deterministic={bool(cfg.train.deterministic)})", flush=True)

    device = torch.device(cfg.train.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Device: {device}")

    # --- Feature schema ---
    feature_config = cfg.feature
    action_feature = feature_config["actions"]
    state_feature = feature_config["state"]
    image_feature = feature_config["images"]

    action_dim = int(np.prod(action_feature.shape))
    state_dim = int(np.prod(state_feature.shape))
    action_horizon = action_feature.window_size
    n_obs_steps = state_feature.window_size
    n_image_obs_steps = image_feature.window_size
    print(
        f"FeatureConfig: action_dim={action_dim}, state_dim={state_dim}, "
        f"action_horizon={action_horizon}, image_shape={tuple(image_feature.shape)}, "
        f"state_obs_steps={n_obs_steps}, image_obs_steps={n_image_obs_steps}",
        flush=True,
    )

    # --- Data loaders ---
    sampling = cfg.dataset.sampling
    dataset_seed = int(cfg.seed if sampling.global_seed is None else sampling.global_seed)
    task_filter = cfg.dataset.task_filter
    include_task_slugs = list(task_filter.include_task_slugs) if len(task_filter.include_task_slugs) > 0 else None
    exclude_task_slugs = list(task_filter.exclude_task_slugs) if len(task_filter.exclude_task_slugs) > 0 else None
    dataset_common: dict[str, Any] = dict(
        feature_config=feature_config,
        global_seed=dataset_seed,
        k_passes=sampling.k_passes,
        active_window_shards=sampling.active_window_shards,
        profile_timing=sampling.profile_timing,
        profile_every_samples=sampling.profile_every_samples,
        log_stall_ms=sampling.log_stall_ms,
        locality_block_size=sampling.locality_block_size,
        predecode_next_block=sampling.predecode_next_block,
        frame_cache_max_entries=sampling.frame_cache_max_entries,
        cameras=list(cfg.dataset.cameras),
        val_fraction=cfg.dataset.split.val_fraction,
        split_seed=cfg.dataset.split.split_seed,
        include_task_slugs=include_task_slugs,
        exclude_task_slugs=exclude_task_slugs,
    )
    loader = cfg.dataset.loader
    train_loader = create_robot_dataloader(
        data_dir=cfg.dataset.data_dir,
        batch_size=loader.batch_size,
        num_workers=loader.num_workers,
        prefetch_factor=loader.prefetch_factor,
        split="train",
        repeat=True,
        **dataset_common,
    )
    val_loader = create_robot_dataloader(
        data_dir=cfg.dataset.data_dir,
        batch_size=loader.batch_size,
        num_workers=loader.num_workers,
        prefetch_factor=loader.prefetch_factor,
        split="val",
        repeat=False,
        **dataset_common,
    )

    # --- Processor ---
    processor = RobotProcessor(
        data_dir=cfg.dataset.data_dir,
        config=cfg.processor,
        feature_config=feature_config,
        include_task_slugs=include_task_slugs,
        exclude_task_slugs=exclude_task_slugs,
    )

    # --- Model ---
    if str(cfg.model.policy_head_type) == "transformer":
        model = FlowMatchingTransformerAttentionNetwork(
            action_dim=action_dim,
            horizon=action_horizon,
            robot_state_dim=state_dim,
            n_obs_steps=n_obs_steps,
            n_image_obs_steps=n_image_obs_steps,
            num_cameras=len(cfg.dataset.cameras),
            num_objects=len(cfg.processor.obj_to_idx),
            num_containers=len(cfg.processor.container_to_idx),
            input_shape=tuple(image_feature.shape),
            config=cfg.model,
        ).to(device)
    else:
        model = FlowMatchingAttentionNetwork(
            action_dim=action_dim,
            horizon=action_horizon,
            robot_state_dim=state_dim,
            n_obs_steps=n_obs_steps,
            num_cameras=len(cfg.dataset.cameras),
            num_objects=len(cfg.processor.obj_to_idx),
            num_containers=len(cfg.processor.container_to_idx),
            input_shape=tuple(image_feature.shape),
            config=cfg.model,
        ).to(device)

    total_params, trainable_params = count_params(model)
    pct = 100.0 * float(trainable_params) / max(1, int(total_params))
    print(
        f"Model: {model.__class__.__name__}  "
        f"total_params={total_params//1000000:,d}M  trainable_params={trainable_params//1000000:,d}M  "
        f"trainable_pct={pct:.1f}%",
        flush=True,
    )
    if hasattr(cfg.model, "policy_head_type"):
        extra = f"policy_head_type={cfg.model.policy_head_type}"
        if str(cfg.model.policy_head_type) == "transformer" and hasattr(cfg.model, "transformer_context_mode"):
            extra += f", transformer_context_mode={cfg.model.transformer_context_mode}"
        print(f"Model config: {extra}", flush=True)

    # --- Algorithm ---
    flow_algo = FlowMatchingAlgorithm(config=cfg.algo)

    optimizer = optim.AdamW(
        model.parameters(),
        lr=cfg.train.lr,
        weight_decay=cfg.train.weight_decay,
    )

    lr_sched_cfg = cfg.train.lr_schedule
    scheduler = build_lr_scheduler(
        optimizer,
        total_steps=cfg.train.num_steps,
        warmup_steps=lr_sched_cfg.warmup_steps,
        schedule_type=lr_sched_cfg.type,
        min_lr_ratio=lr_sched_cfg.min_lr_ratio,
    )
    resume_step = 0
    scaler_state_dict = None
    resume_path = resolve_resume_checkpoint(args.resume, out_dir)
    if args.resume and resume_path is None:
        raise FileNotFoundError(f"No checkpoint found for --resume {args.resume!r} under {out_dir / 'checkpoints'}")
    if resume_path is not None:
        if not resume_path.exists():
            raise FileNotFoundError(f"Resume checkpoint does not exist: {resume_path}")
        checkpoint = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        if "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        else:
            print(f"Warning: {resume_path} has no optimizer_state_dict; optimizer will start fresh.", flush=True)
        if "scheduler_state_dict" in checkpoint and scheduler is not None:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        else:
            print(f"Warning: {resume_path} has no scheduler_state_dict; scheduler will start fresh.", flush=True)
        scaler_state_dict = checkpoint.get("scaler_state_dict")
        resume_step = int(checkpoint.get("step", 0) or 0)
        print(f"Loaded resume checkpoint: {resume_path} (step={resume_step})", flush=True)
    print(
        f"LR schedule: {lr_sched_cfg.type}, "
        f"warmup={lr_sched_cfg.warmup_steps} steps, "
        f"min_lr_ratio={lr_sched_cfg.min_lr_ratio}"
    )

    # --- Logger ---
    wb = cfg.logging.wandb
    logger = ExperimentLogger(
        enabled=wb.enabled,
        out_dir=out_dir,
        wandb_project=wb.project,
        wandb_entity=wb.entity,
        wandb_run_name=wb.run_name,
        run_config=cfg.to_json_dict(),
    )

    # --- Policy wrapper, evaluator, trainer ---
    policy = RobotFlowPolicyWrapper(
        model=model,
        processor=processor,
        cameras=list(cfg.dataset.cameras),
        feature_config=feature_config,
    )
    adapter = ImageInputAdapter(feature_config=feature_config, cameras=tuple(cfg.dataset.cameras))
    evaluator = RobotFlowEvaluator(
        policy=policy,
        input_adapter=adapter,
        flow_algo=flow_algo,
        val_loader=val_loader,
        out_dir=out_dir,
        logger=logger,
        device=device,
        cfg=cfg.train,
    )

    trainer = RobotFlowTrainer(
        policy=policy,
        input_adapter=adapter,
        flow_algo=flow_algo,
        optimizer=optimizer,
        scheduler=scheduler,
        train_loader=train_loader,
        train_cfg=cfg.train,
        evaluator=evaluator,
        logger=logger,
        device=device,
        out_dir=out_dir,
        run_config=cfg,
        start_step=resume_step,
        scaler_state_dict=scaler_state_dict,
    )
    trainer.train()
    logger.close()


if __name__ == "__main__":
    main()

'''
cd /home/guanhua/robopolicy
conda activate robopolicy

CUDA_VISIBLE_DEVICES=1 python scripts/policies/test_robot_flow_trainer_v2.py \
  --config /home/guanhua/robopolicy/src/policies/config/06_02/fanuc_haptic_random_20eps_delta_dist005_60.json \
  --resume latest

CUDA_VISIBLE_DEVICES=1 python scripts/policies/test_robot_flow_trainer_v2.py \
  --config /home/guanhua/robopolicy/src/policies/config/06_02/fanuc_haptic_random_40eps_delta_dist005_60.json \
  --resume latest

CUDA_VISIBLE_DEVICES=1 python scripts/policies/test_robot_flow_trainer_v2.py \
  --config /home/guanhua/robopolicy/src/policies/config/06_02/fanuc_haptic_random_60eps_delta_dist005_60.json \
  --resume latest
'''
