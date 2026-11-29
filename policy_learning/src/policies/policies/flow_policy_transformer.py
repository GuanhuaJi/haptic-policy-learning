#!/usr/bin/env python
"""Transformer-based flow matching policy network (image-conditioned).

This mirrors `policies.policies.flow_policy.FlowMatchingAttentionNetwork`, but
replaces the conv U-Net head with a DiT-style AdaLN Transformer action decoder.

Pipeline:
  - DINOv2 patch tokens per (obs_step, camera) image
  - task-conditioned learnable query tokens (object_id, container_id)
  - fusion/pooling (cross-attn or self-attn) -> small set of context tokens
  - TransformerActionDecoder: self-attn over action horizon + cross-attn to context tokens

The network exposes the same public API used by the training loop:
  - compute_loss(actions, robot_state, images, task_indices, flow_algo=None) -> loss
  - generate_actions(robot_state, images, task_indices, ...) -> sampled actions
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from policies.modules.force.force_encoder import ForceWindowEncoder
from policies.modules.fusion.attention_projector import CrossAttentionPooling, SelfAttentionPooling
from policies.modules.policy_head.transformer import TransformerActionDecoder, TransformerActionDecoderConfig
from policies.modules.task.learnable_query import LearnableQueryTokens
from policies.modules.vision.dino import DinoImageEncoder
from policies.policies.flow_policy_config import AttentionModelConfig


class FlowMatchingTransformerAttentionNetwork(nn.Module):
    """Flow matching network with task-conditioned query fusion + transformer action decoder."""

    def __init__(
        self,
        *,
        action_dim: int,
        horizon: int,
        robot_state_dim: int,
        n_obs_steps: int = 1,
        n_image_obs_steps: int | None = None,
        num_cameras: int = 2,
        num_objects: int = 3,
        num_containers: int = 3,
        input_shape: tuple[int, int, int] = (3, 224, 224),
        config: AttentionModelConfig | None = None,
    ) -> None:
        super().__init__()
        if config is None:
            config = AttentionModelConfig()
        self._config = config

        self.action_dim = int(action_dim)
        self.horizon = int(horizon)
        self.robot_state_dim = int(robot_state_dim)
        self.n_obs_steps = int(n_obs_steps)
        self.n_image_obs_steps = int(n_image_obs_steps if n_image_obs_steps is not None else n_obs_steps)
        self.num_cameras = int(num_cameras)

        self.num_objects = int(num_objects)
        self.num_containers = int(num_containers)
        self.num_query_tokens = int(config.num_query_tokens)
        if self.num_query_tokens != 2:
            raise ValueError(
                "FlowMatchingTransformerAttentionNetwork expects exactly 2 query tokens: "
                "one for object_id and one for container_id."
            )

        self.context_mode = str(getattr(config, "transformer_context_mode", "fused_queries"))
        self.pooled_dim = int(config.pooled_dim)
        self.context_dim = int(getattr(config, "transformer_context_dim", self.pooled_dim))
        self.camera_feature_combine = str(config.camera_feature_combine)

        # Derive the effective crop target: prefer crop_size, fall back to raw_image_size.
        effective_crop_size = config.crop_size if config.crop_size != 224 or config.raw_image_size != 256 else config.crop_size
        crop_shape = (effective_crop_size, effective_crop_size) if config.crop else None

        # auto_resize_to_224: only needed when crop=False and the input isn't already 224.
        auto_resize = (not config.crop) and (int(input_shape[1]) != 224 or int(input_shape[2]) != 224)
        self.image_encoder = DinoImageEncoder(
            model_size=config.vision_model_size,
            input_shape=input_shape,
            crop_shape=crop_shape,
            crop_is_random=config.crop_is_random,
            freeze_backbone=config.freeze_vision_backbone,
            auto_resize_to_224=auto_resize,
        )

        d = int(self.image_encoder.model_dim)
        self.obj_query = LearnableQueryTokens(num_query_tokens=1, dim=d, num_tasks=self.num_objects)
        self.cont_query = LearnableQueryTokens(num_query_tokens=1, dim=d, num_tasks=self.num_containers)

        self.fusion: nn.Module | None = None
        self.concat_proj: nn.Module | None = None
        if self.context_mode == "fused_queries":
            fusion_type = str(getattr(config, "fusion_type", "cross"))
            if fusion_type == "cross":
                self.fusion = CrossAttentionPooling(
                    input_shape=(d, 1, 1),
                    embed_dim=d,
                    out_dim=self.pooled_dim,
                    num_layers=config.fusion_num_layers,
                    num_heads=config.fusion_num_heads,
                    ff_dim=config.fusion_ff_dim,
                    dropout=config.fusion_dropout,
                    mask_type=config.fusion_mask_type,
                )
            elif fusion_type == "self":
                self.fusion = SelfAttentionPooling(
                    input_shape=(d, 1, 1),
                    embed_dim=d,
                    out_dim=self.pooled_dim,
                    num_layers=config.fusion_num_layers,
                    num_heads=config.fusion_num_heads,
                    ff_dim=config.fusion_ff_dim,
                    dropout=config.fusion_dropout,
                )
            else:
                raise ValueError(f"Unknown fusion_type={fusion_type!r} (expected 'cross' or 'self').")
            if self.context_dim != self.pooled_dim:
                raise ValueError(
                    "When transformer_context_mode='fused_queries', transformer_context_dim must equal pooled_dim. "
                    f"Got transformer_context_dim={self.context_dim}, pooled_dim={self.pooled_dim}."
                )
        elif self.context_mode == "concat_tokens":
            # In concat_tokens mode, the decoder context is [query_tokens, patch_tokens] projected to context_dim.
            self.concat_proj = nn.Sequential(
                nn.LayerNorm(d),
                nn.Linear(d, self.context_dim),
            )
        else:
            raise ValueError(
                f"Unknown transformer_context_mode={self.context_mode!r} "
                "(expected 'fused_queries' or 'concat_tokens')."
            )

        dec_cfg = TransformerActionDecoderConfig(
            d_model=int(config.transformer_d_model),
            n_layers=int(config.transformer_n_layers),
            n_heads=int(config.transformer_n_heads),
            ff_dim=int(config.transformer_ff_dim),
            time_embed_dim=int(config.transformer_time_embed_dim),
            dropout=float(config.transformer_dropout),
            attention_dropout=float(config.transformer_attention_dropout),
        )
        self.policy_head = TransformerActionDecoder(
            action_dim=self.action_dim,
            horizon=self.horizon,
            context_dim=self.context_dim,
            robot_state_dim=self.robot_state_dim,
            config=dec_cfg,
            use_state=bool(getattr(config, "use_state", True)),
            n_obs_steps=self.n_obs_steps,
            state_encoder_type=str(getattr(config, "state_encoder_type", "mean")),
            state_encoder_hidden_dim=int(getattr(config, "state_encoder_hidden_dim", 256)),
            state_encoder_num_layers=int(getattr(config, "state_encoder_num_layers", 1)),
            state_encoder_dropout=float(getattr(config, "state_encoder_dropout", 0.0)),
            state_encoder_relative_history=bool(
                getattr(config, "state_encoder_relative_history", False)
            ),
        )

        self.state_trajectory_aux_weight = float(
            getattr(config, "state_trajectory_aux_weight", 0.0)
        )
        self.state_trajectory_lags = tuple(
            int(v) for v in getattr(config, "state_trajectory_lags", (1, 3, 7, 11, 19))
        )
        self.state_alias_aux_weight = float(getattr(config, "state_alias_aux_weight", 0.0))
        self.state_alias_pose_temperature = float(
            getattr(config, "state_alias_pose_temperature", 0.10)
        )
        self.state_alias_action_threshold = float(
            getattr(config, "state_alias_action_threshold", 0.10)
        )
        self.state_alias_cosine_margin = float(
            getattr(config, "state_alias_cosine_margin", 0.20)
        )

        self.trajectory_aux_head: nn.Module | None = None
        if self.state_trajectory_aux_weight > 0:
            if not bool(getattr(config, "state_encoder_relative_history", False)):
                raise ValueError("state trajectory auxiliary loss requires state_encoder_relative_history=True")
            if not self.state_trajectory_lags:
                raise ValueError("state_trajectory_lags must not be empty when its auxiliary loss is enabled")
            if min(self.state_trajectory_lags) <= 0 or max(self.state_trajectory_lags) >= self.n_obs_steps:
                raise ValueError(
                    "state_trajectory_lags must be positive and smaller than n_obs_steps; "
                    f"got {self.state_trajectory_lags} for n_obs_steps={self.n_obs_steps}"
                )
            trajectory_dim = int(getattr(config, "state_encoder_hidden_dim", 256))
            target_dim = len(self.state_trajectory_lags) * self.robot_state_dim
            self.trajectory_aux_head = nn.Linear(trajectory_dim, target_dim)
        if self.state_alias_aux_weight > 0 and not bool(
            getattr(config, "state_encoder_relative_history", False)
        ):
            raise ValueError("state alias auxiliary loss requires state_encoder_relative_history=True")
        if self.state_alias_pose_temperature <= 0:
            raise ValueError("state_alias_pose_temperature must be positive")

        self.drop_external_camera_prob = float(
            getattr(config, "drop_external_camera_prob", 0.0)
        )
        self.drop_wrist_camera_prob = float(getattr(config, "drop_wrist_camera_prob", 0.0))
        self.drop_all_vision_prob = float(getattr(config, "drop_all_vision_prob", 0.0))
        self.drop_state_prob = float(getattr(config, "drop_state_prob", 0.0))
        dropout_probs = (
            self.drop_external_camera_prob,
            self.drop_wrist_camera_prob,
            self.drop_all_vision_prob,
            self.drop_state_prob,
        )
        if any(p < 0 or p > 1 for p in dropout_probs) or sum(dropout_probs) > 1.0 + 1e-9:
            raise ValueError(
                "modality dropout probabilities must each be in [0,1] and sum to at most one"
            )
        if (self.drop_external_camera_prob > 0 or self.drop_wrist_camera_prob > 0) and self.num_cameras < 2:
            raise ValueError("camera-specific dropout requires at least two cameras")
        self._last_loss_components: dict[str, float] = {}

        # Optional force/torque modality: encode a per-step wrench window into
        # extra context token(s) appended to the decoder cross-attention input.
        self.use_force = bool(getattr(config, "use_force", False))
        self.force_encoder: nn.Module | None = None
        if self.use_force:
            self.force_dim = int(config.force_dim)
            self.force_window = int(config.force_window)
            self.force_encoder = ForceWindowEncoder(
                force_dim=self.force_dim,
                window=self.force_window,
                hidden=int(config.force_encoder_hidden),
                out_dim=self.context_dim,  # match context so it can be concatenated
                num_layers=int(config.force_encoder_layers),
                kernel_size=int(config.force_encoder_kernel_size),
                num_tokens=int(config.force_num_tokens),
                dropout=float(config.force_dropout),
            )

        self.flow_algo = None
        self._architecture_config: dict[str, Any] = {
            "action_dim": self.action_dim,
            "horizon": self.horizon,
            "robot_state_dim": self.robot_state_dim,
            "n_obs_steps": self.n_obs_steps,
            "n_image_obs_steps": self.n_image_obs_steps,
            "num_cameras": self.num_cameras,
            "num_objects": self.num_objects,
            "num_containers": self.num_containers,
            "input_shape": input_shape,
            "config": config.model_dump(),
        }

    def set_flow_algo(self, flow_algo):
        self.flow_algo = flow_algo
        return self

    def _apply_training_modality_dropout(
        self, robot_state: Tensor, images: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Apply one mutually exclusive modality-drop condition per sample."""

        total_prob = (
            self.drop_external_camera_prob
            + self.drop_wrist_camera_prob
            + self.drop_all_vision_prob
            + self.drop_state_prob
        )
        if not self.training or total_prob <= 0:
            return robot_state, images

        draw = torch.rand(int(robot_state.shape[0]), device=robot_state.device)
        boundary = 0.0
        dropped_images = images.clone()
        dropped_state = robot_state.clone()

        next_boundary = boundary + self.drop_external_camera_prob
        external_mask = (draw >= boundary) & (draw < next_boundary)
        dropped_images[external_mask, :, 0] = 0
        boundary = next_boundary

        next_boundary = boundary + self.drop_wrist_camera_prob
        wrist_mask = (draw >= boundary) & (draw < next_boundary)
        dropped_images[wrist_mask, :, 1] = 0
        boundary = next_boundary

        next_boundary = boundary + self.drop_all_vision_prob
        vision_mask = (draw >= boundary) & (draw < next_boundary)
        dropped_images[vision_mask] = 0
        boundary = next_boundary

        next_boundary = boundary + self.drop_state_prob
        state_mask = (draw >= boundary) & (draw < next_boundary)
        dropped_state[state_mask] = 0
        return dropped_state, dropped_images

    def _trajectory_auxiliary_losses(
        self, robot_state: Tensor, actions: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Compute history reconstruction and action-aware hard-pair losses."""

        _, trajectory = self.policy_head.encode_state(robot_state)
        if trajectory is None:
            raise RuntimeError("state auxiliary losses require an LSTM trajectory bottleneck")

        zero = trajectory.sum() * 0.0
        trajectory_loss = zero
        if self.trajectory_aux_head is not None:
            target = torch.cat(
                [robot_state[:, -(lag + 1)] - robot_state[:, -1] for lag in self.state_trajectory_lags],
                dim=-1,
            ).detach()
            trajectory_loss = F.smooth_l1_loss(self.trajectory_aux_head(trajectory), target)

        alias_loss = zero
        batch_size = int(robot_state.shape[0])
        if self.state_alias_aux_weight > 0 and batch_size > 1:
            latest = robot_state[:, -1].detach()
            pose_distance = torch.cdist(latest.float(), latest.float(), p=2)
            diagonal = torch.eye(batch_size, device=pose_distance.device, dtype=torch.bool)
            pose_distance = pose_distance.masked_fill(diagonal, float("inf"))
            pair_index = pose_distance.argmin(dim=1)
            row_index = torch.arange(batch_size, device=pose_distance.device)
            nearest_pose_distance = pose_distance[row_index, pair_index]

            flat_actions = actions.detach().flatten(start_dim=1).float()
            action_distance = (
                (flat_actions - flat_actions[pair_index]).square().mean(dim=1) + 1e-12
            ).sqrt()
            pose_weight = torch.exp(
                -nearest_pose_distance / self.state_alias_pose_temperature
            )
            action_strength = F.relu(action_distance - self.state_alias_action_threshold)
            pair_weight = pose_weight * action_strength

            normalized_trajectory = F.normalize(trajectory.float(), dim=-1)
            pair_cosine = (normalized_trajectory * normalized_trajectory[pair_index]).sum(dim=-1)
            pair_penalty = F.relu(pair_cosine - self.state_alias_cosine_margin)
            alias_loss = (pair_weight * pair_penalty).sum() / pair_weight.sum().clamp_min(1e-8)

        return trajectory_loss, alias_loss

    def _encode_force_tokens(self, force: Tensor | None, B: int) -> Tensor:
        """Encode the current-step force window into context token(s).

        force: (B, T_force, W_f, force_dim) — the per-step force history window.
        Uses the current (last, since future=0) observation step.
        Returns (B, num_force_tokens, context_dim).
        """
        if self.force_encoder is None:
            raise RuntimeError("force_encoder is not initialized")
        if force is None:
            raise ValueError("use_force=True but no `force` was provided to encode_observations.")
        if force.ndim != 4:
            raise ValueError(
                f"Expected force of shape (B, T_force, W_f, force_dim), got {tuple(force.shape)}"
            )
        if int(force.shape[0]) != B or int(force.shape[1]) < 1:
            raise ValueError(
                f"force batch/step mismatch: got {tuple(force.shape[:2])}, expected batch B={B} and at least one step"
            )
        force_now = force[:, -1]  # (B, W_f, force_dim) — current step
        return self.force_encoder(force_now)  # (B, num_force_tokens, context_dim)

    def encode_observations(
        self,
        *,
        robot_state: Tensor,
        images: Tensor,
        task_indices: Tensor | None,
        force: Tensor | None = None,
    ) -> dict[str, Tensor]:
        # robot_state: (B, n_obs_steps, Dr)
        B, n_state_steps = int(robot_state.shape[0]), int(robot_state.shape[1])
        if n_state_steps != self.n_obs_steps:
            raise ValueError(f"Expected state n_obs_steps={self.n_obs_steps}, got {n_state_steps}")

        # State history and image history are intentionally independent: a
        # long proprioceptive window should not require 20 expensive DINO passes.
        # images: (B, n_image_obs_steps, Nc, C, H, W)
        if images.ndim != 6:
            raise ValueError(
                f"Expected images to have shape (B,n_image_obs_steps,Nc,C,H,W), got {tuple(images.shape)}"
            )
        n_image_steps = int(images.shape[1])
        if int(images.shape[0]) != B or n_image_steps != self.n_image_obs_steps:
            raise ValueError(
                "images batch/step mismatch: got "
                f"{tuple(images.shape[:2])}, expected (B={B}, n_image_obs_steps={self.n_image_obs_steps})"
            )
        if int(images.shape[2]) != self.num_cameras:
            raise ValueError(f"Expected num_cameras={self.num_cameras}, got {int(images.shape[2])}")

        images_flat = images.reshape(-1, *images.shape[-3:])  # (B*n_image_steps*Nc, C, H, W)
        patch_tokens = self.image_encoder(images_flat, output="patch")  # (Bflat, L, D)
        Bflat = int(patch_tokens.shape[0])

        # Build per-image task indices of shape (Bflat,2).
        if task_indices is None:
            raise ValueError("task_indices is required (object_id, container_id)")
        if task_indices.ndim != 2 or int(task_indices.shape[1]) != 2:
            raise ValueError(
                "task_indices must have shape (B,2) or (B*n_obs_steps,2) or (Bflat,2), "
                f"got {tuple(task_indices.shape)}"
            )

        task_flat: Tensor
        if int(task_indices.shape[0]) == B:
            task_step = task_indices.repeat_interleave(n_image_steps, dim=0)  # (B*n_image_steps,2)
        else:
            task_step = task_indices

        if int(task_step.shape[0]) == B * n_image_steps:
            task_flat = task_step.repeat_interleave(self.num_cameras, dim=0)  # (Bflat,2)
        elif int(task_step.shape[0]) == Bflat:
            task_flat = task_step
        else:
            raise ValueError(
                f"task_indices batch mismatch: got {int(task_indices.shape[0])}, expected {B}, {B*n_image_steps}, or {Bflat}"
            )

        obj = task_flat[:, 0].to(device=patch_tokens.device, dtype=torch.long)
        cont = task_flat[:, 1].to(device=patch_tokens.device, dtype=torch.long)
        if (obj < 0).any() or (obj >= self.num_objects).any():
            raise ValueError("object_id out of range")
        if (cont < 0).any() or (cont >= self.num_containers).any():
            raise ValueError("container_id out of range")

        q_obj = self.obj_query(
            batch_size=Bflat,
            device=patch_tokens.device,
            dtype=patch_tokens.dtype,
            task_ids=obj,
        )  # (Bflat,1,D)
        q_cont = self.cont_query(
            batch_size=Bflat,
            device=patch_tokens.device,
            dtype=patch_tokens.dtype,
            task_ids=cont,
        )  # (Bflat,1,D)
        q = torch.cat([q_obj, q_cont], dim=1)  # (Bflat,2,D)

        if self.context_mode == "fused_queries":
            if self.fusion is None:
                raise RuntimeError("fusion module is not initialized")
            pooled = self.fusion(patch_tokens, query_tokens=q)  # (Bflat, 2, pooled_dim)

            # Reshape back to per-step, per-camera: (B, n_obs_steps, Nc, Tq, pooled_dim)
            per_img = pooled.reshape(B, n_image_steps, self.num_cameras, self.num_query_tokens, self.pooled_dim)

            # Combine cameras into the context token set.
            if self.camera_feature_combine == "concat":
                per_step_tokens = per_img.reshape(
                    B, n_image_steps, self.num_cameras * self.num_query_tokens, self.pooled_dim
                )
            else:
                per_step_tokens = per_img.mean(dim=2)  # (B, n_obs_steps, Tq, pooled_dim)

            # Flatten obs steps into the context sequence: (B, L_ctx, pooled_dim)
            context = per_step_tokens.reshape(B, -1, self.pooled_dim)
            if self.use_force:
                force_tokens = self._encode_force_tokens(force, B)
                context = torch.cat([context, force_tokens], dim=1)
            return {"context": context, "robot_state": robot_state}

        # concat_tokens mode: context = [query_tokens, patch_tokens] for each image.
        if self.concat_proj is None:
            raise RuntimeError("concat_proj is not initialized")
        ctx_per_img = torch.cat([q, patch_tokens], dim=1)  # (Bflat, 2+L, D)
        ctx_per_img = self.concat_proj(ctx_per_img)  # (Bflat, 2+L, context_dim)
        Tctx = int(ctx_per_img.shape[1])

        per_img_ctx = ctx_per_img.reshape(B, n_image_steps, self.num_cameras, Tctx, self.context_dim)
        if self.camera_feature_combine == "concat":
            per_step_ctx = per_img_ctx.reshape(B, n_image_steps, self.num_cameras * Tctx, self.context_dim)
        else:
            # Mean across cameras at aligned token positions (same tokenization per camera).
            per_step_ctx = per_img_ctx.mean(dim=2)  # (B, n_obs_steps, Tctx, context_dim)

        context = per_step_ctx.reshape(B, -1, self.context_dim)
        if self.use_force:
            force_tokens = self._encode_force_tokens(force, B)
            context = torch.cat([context, force_tokens], dim=1)
        return {"context": context, "robot_state": robot_state}

    def forward(self, x: Tensor, timestep: Tensor, global_cond: dict[str, Tensor]) -> Tensor:
        context = global_cond["context"]
        robot_state = global_cond["robot_state"]
        return self.policy_head(x, timestep, context=context, robot_state=robot_state)

    def compute_loss(
        self,
        actions: Tensor,
        robot_state: Tensor,
        images: Tensor,
        task_indices: Tensor,
        force: Tensor | None = None,
        flow_algo=None,
    ) -> Tensor:
        if flow_algo is None:
            flow_algo = self.flow_algo
        if flow_algo is None:
            raise ValueError("flow_algo must be provided or set via set_flow_algo()")

        conditioned_state, conditioned_images = self._apply_training_modality_dropout(
            robot_state, images
        )
        global_cond = self.encode_observations(
            robot_state=conditioned_state,
            images=conditioned_images,
            task_indices=task_indices,
            force=force,
        )

        def vector_field_net(x_t, t, global_cond):
            return self(x_t, t, global_cond)

        flow_loss = flow_algo.compute_loss(
            vector_field_net=vector_field_net, x_1=actions, global_cond=global_cond
        )
        trajectory_loss = flow_loss.detach().new_zeros(())
        alias_loss = flow_loss.detach().new_zeros(())
        total_loss = flow_loss
        if self.training and (
            self.state_trajectory_aux_weight > 0 or self.state_alias_aux_weight > 0
        ):
            trajectory_loss, alias_loss = self._trajectory_auxiliary_losses(robot_state, actions)
            total_loss = (
                flow_loss
                + self.state_trajectory_aux_weight * trajectory_loss
                + self.state_alias_aux_weight * alias_loss
            )
        self._last_loss_components = {
            "flow": float(flow_loss.detach().item()),
            "trajectory": float(trajectory_loss.detach().item()),
            "alias": float(alias_loss.detach().item()),
            "total": float(total_loss.detach().item()),
        }
        return total_loss

    def generate_actions(
        self,
        *,
        robot_state: Tensor,
        images: Tensor,
        task_indices: Tensor,
        force: Tensor | None = None,
        batch_size: int | None = None,
        flow_algo=None,
        guidance_scale: float | None = None,
        uncond_task_indices: Tensor | None = None,
    ) -> Tensor:
        if flow_algo is None:
            flow_algo = self.flow_algo
        if flow_algo is None:
            raise ValueError("flow_algo must be provided or set via set_flow_algo()")

        if batch_size is None:
            batch_size = int(robot_state.shape[0])

        global_cond = self.encode_observations(
            robot_state=robot_state, images=images, task_indices=task_indices, force=force
        )
        device = robot_state.device
        initial_noise = torch.randn(batch_size, self.horizon, self.action_dim, device=device, dtype=robot_state.dtype)

        def vector_field_net(x_t, t, global_cond):
            return self(x_t, t, global_cond)

        uncond_global_cond = None
        if uncond_task_indices is not None:
            uncond_global_cond = self.encode_observations(
                robot_state=robot_state, images=images, task_indices=uncond_task_indices, force=force
            )

        return flow_algo.generate_samples(
            vector_field_net=vector_field_net,
            initial_noise=initial_noise,
            global_cond=global_cond,
            guidance_scale=guidance_scale,
            uncond_global_cond=uncond_global_cond,
        )

    def save_checkpoint(
        self,
        path: str | Path,
        optimizer_state_dict: dict | None = None,
        epoch: int | None = None,
        loss: float | None = None,
        extra_info: dict[str, Any] | None = None,
    ):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint = {"model_state_dict": self.state_dict(), "architecture_config": self._architecture_config}

        if self.flow_algo is not None:
            checkpoint["flow_config"] = self.flow_algo.config.model_dump()

        if optimizer_state_dict is not None:
            checkpoint["optimizer_state_dict"] = optimizer_state_dict
        if epoch is not None:
            checkpoint["epoch"] = epoch
        if loss is not None:
            checkpoint["loss"] = loss
        if extra_info is not None:
            checkpoint["extra_info"] = extra_info

        torch.save(checkpoint, path)

    @classmethod
    def from_checkpoint(
        cls,
        path: str | Path,
        device: str | torch.device = "cpu",
        load_flow_algo: bool = True,
    ) -> tuple["FlowMatchingTransformerAttentionNetwork", dict]:
        path = Path(path)
        checkpoint = torch.load(path, map_location=device)

        arch = dict(checkpoint["architecture_config"])
        if "config" in arch and isinstance(arch["config"], dict):
            arch["config"] = AttentionModelConfig(**arch["config"])
        model = cls(**arch)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(device)

        if load_flow_algo and "flow_config" in checkpoint:
            from policies.algorithms.flow_matching import FlowMatchingAlgorithm, FlowMatchingConfig

            flow_config = FlowMatchingConfig(**checkpoint["flow_config"])
            model.set_flow_algo(FlowMatchingAlgorithm(flow_config))

        extra_dict = {
            "optimizer_state_dict": checkpoint.get("optimizer_state_dict"),
            "epoch": checkpoint.get("epoch"),
            "loss": checkpoint.get("loss"),
            "extra_info": checkpoint.get("extra_info"),
            "flow_config": checkpoint.get("flow_config"),
        }
        return model, extra_dict
