#!/usr/bin/env python
"""
Entry point for training state-conditioned robot flow policies (no images).

This mirrors `scripts/policies/test_robot_flow_trainer_v2.py` but builds a
state-only model and allows RunConfig.feature to omit the `images` feature.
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
from policies.policies.flow_policy_env_state import FlowMatchingEnvStateAttentionNetwork
from policies.training.evaluator import RobotFlowEvaluator
from policies.training.input_adapters import EnvStateTokenInputAdapter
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
    def lr_lambda(current_step: int) -> float:
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        if schedule_type == "constant":
            return 1.0
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--config", type=str, required=True, help="Path to a RunConfig JSON.")
    return parser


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

    feature_config = cfg.feature
    action_feature = feature_config["actions"]
    state_feature = feature_config["state"]
    env_state_feature = feature_config["env_state"]

    action_dim = int(np.prod(action_feature.shape))
    state_dim = int(np.prod(state_feature.shape))
    env_state_dim = int(np.prod(env_state_feature.shape))
    action_horizon = action_feature.window_size
    n_obs_steps = state_feature.window_size
    print(
        f"FeatureConfig (env-state): action_dim={action_dim}, state_dim={state_dim}, env_state_dim={env_state_dim}, "
        f"action_horizon={action_horizon}, n_obs_steps={n_obs_steps}",
        flush=True,
    )

    sampling = cfg.dataset.sampling
    dataset_seed = int(cfg.seed if sampling.global_seed is None else sampling.global_seed)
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

    processor = RobotProcessor(
        data_dir=cfg.dataset.data_dir,
        config=cfg.processor,
        feature_config=feature_config,
    )

    model = FlowMatchingEnvStateAttentionNetwork(
        action_dim=action_dim,
        horizon=action_horizon,
        robot_state_dim=state_dim,
        env_state_dim=env_state_dim,
        n_obs_steps=n_obs_steps,
        num_objects=len(cfg.processor.obj_to_idx),
        num_containers=len(cfg.processor.container_to_idx),
        config=cfg.model,
    ).to(device)

    flow_algo = FlowMatchingAlgorithm(config=cfg.algo)
    model.set_flow_algo(flow_algo)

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

    wb = cfg.logging.wandb
    logger = ExperimentLogger(
        enabled=wb.enabled,
        out_dir=out_dir,
        wandb_project=wb.project,
        wandb_entity=wb.entity,
        wandb_run_name=wb.run_name,
        run_config=cfg.to_json_dict(),
    )

    policy = RobotFlowPolicyWrapper(
        model=model,
        processor=processor,
        cameras=list(cfg.dataset.cameras),
        feature_config=feature_config,
    )
    adapter = EnvStateTokenInputAdapter(feature_config=feature_config)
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
    )
    trainer.train()
    logger.close()


if __name__ == "__main__":
    main()

