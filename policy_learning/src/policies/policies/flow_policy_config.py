"""Shared configuration for flow policy networks."""

from __future__ import annotations

from typing import Literal, Tuple

from pydantic import BaseModel, ConfigDict


class AttentionModelConfig(BaseModel):
    """Configuration for vision+fusion flow policy networks.

    Also reused by state-only policies for shared policy-head hyperparameters.
    """

    # Released JSON configs and checkpoints may contain newer model options.
    # Ignore unsupported options while still validating all recognized fields.
    model_config = ConfigDict(extra="ignore", frozen=True)

    # Vision — image dimensions
    raw_image_size: int = 256
    crop_size: int = 224
    crop: bool = True
    crop_is_random: bool = True
    # Optional deployment/source preprocessing for the fixed external camera.
    # Coordinates are (x, y, width, height) in the original BGR camera frame,
    # applied before resizing to raw_image_size. Training datasets that use
    # this option are pre-cropped during conversion.
    external_crop_xywh: Tuple[int, int, int, int] | None = None
    # image_size kept for backward compat with old checkpoints — do not use in new configs.
    image_size: int = 224
    vision_model_size: str = "small"
    freeze_vision_backbone: bool = False
    # Fusion
    pooled_dim: int = 64
    fusion_type: Literal["cross", "self"] = "cross"
    fusion_num_layers: int = 4
    fusion_num_heads: int = 8
    fusion_ff_dim: int = 512
    fusion_dropout: float = 0.1
    fusion_mask_type: str = "none"
    camera_feature_combine: Literal["concat", "mean"] = "concat"
    num_query_tokens: int = 2
    # Policy head
    down_dims: Tuple[int, ...] = (128, 256, 512)
    time_embed_dim: int = 128
    kernel_size: int = 5
    n_groups: int = 8
    use_film_scale_modulation: bool = True

    # ---------------------------------------------------------------------
    # Policy head selection
    # ---------------------------------------------------------------------
    # "conv"         -> FiLMConvPolicyHead (U-Net conv1d)
    # "transformer"  -> TransformerActionDecoder (DiT-style AdaLN decoder)
    policy_head_type: Literal["conv", "transformer"] = "conv"

    # ---------------------------------------------------------------------
    # Transformer action decoder (used when policy_head_type="transformer")
    # ---------------------------------------------------------------------
    # How to construct transformer decoder context tokens from vision:
    # - "fused_queries": pool patch tokens into a small set of query tokens using the fusion module
    # - "concat_tokens": concatenate (learnable query tokens + raw patch tokens) as decoder context
    transformer_context_mode: Literal["fused_queries", "concat_tokens"] = "fused_queries"
    # When transformer_context_mode="concat_tokens", project query+patch tokens to this dim
    # before feeding them into the action decoder.
    transformer_context_dim: int = 256

    transformer_d_model: int = 512
    transformer_n_layers: int = 8
    transformer_n_heads: int = 8
    transformer_ff_dim: int = 2048
    transformer_time_embed_dim: int = 256
    transformer_dropout: float = 0.1
    transformer_attention_dropout: float = 0.0

    # ---------------------------------------------------------------------
    # Env-state token conditioning (state-based policies, no images)
    # ---------------------------------------------------------------------
    # env_state is expected to start with:
    #   env_num_entities * env_entity_dim
    # pose values. These are tokenized into per-entity tokens and pooled using
    # query-conditioned cross-attention (object/container queries).
    # Any trailing env_state dims beyond this base layout are ignored.
    env_num_entities: int = 6
    env_entity_dim: int = 7
    env_token_embed_dim: int = 256

    # How env_state is condensed into a conditioning vector.
    #
    # "attention_pool"  — project all N entity slots into embed_dim tokens, add
    #                     per-slot learnable embeddings, then pool with task-conditioned
    #                     cross-attention queries (obj_query + cont_query).
    #
    # "direct_select"   — use task_indices to directly pick the target-object slot
    #                     (index = object_id) and target-container slot
    #                     (index = num_objects + container_id), project each raw
    #                     7-D pose through a dedicated head to pooled_dim, then
    #                     concatenate.  Simpler / expert-policy baseline; no attention.
    env_state_mode: Literal["attention_pool", "direct_select"] = "attention_pool"
    # When env_state_mode == "direct_select", whether to add a learnable class
    # embedding (one per object / container type) on top of the projected pose.
    # Set to False for a pure pose-only baseline.
    direct_select_use_task_emb: bool = True

    # ---------------------------------------------------------------------
    # Proprioceptive state conditioning (transformer head)
    # ---------------------------------------------------------------------
    # When False, the robot_state input is ignored by the model: its AdaLN
    # embedding is replaced with zeros (dimensions unchanged, so the rest of
    # the pipeline — dataset, processor, deploy client — needs no changes).
    # Use for vision-only ablations to rule out state-induced shortcuts.
    use_state: bool = True

    # How the proprioceptive history is compressed before it is concatenated
    # with the diffusion timestep embedding for AdaLN conditioning.
    # ``mean`` preserves legacy checkpoint behavior. ``lstm`` is recommended
    # for ordered motion histories; ``mlp`` is an order-sensitive baseline.
    state_encoder_type: Literal["mean", "lstm", "mlp"] = "mean"
    state_encoder_hidden_dim: int = 256
    state_encoder_num_layers: int = 1
    state_encoder_dropout: float = 0.0
    # Relative-history mode gives the LSTM [state-current, first-difference]
    # inputs and concatenates the latest absolute state after temporal pooling.
    state_encoder_relative_history: bool = False

    # Train-only state-history objectives. The trajectory target concatenates
    # normalized state offsets from the newest state at the configured lags.
    state_trajectory_aux_weight: float = 0.0
    state_trajectory_lags: Tuple[int, ...] = (1, 3, 7, 11, 19)
    # Action-aware hard-pair loss: nearby newest states with dissimilar future
    # action chunks should not collapse to the same trajectory embedding.
    state_alias_aux_weight: float = 0.0
    state_alias_pose_temperature: float = 0.10
    state_alias_action_threshold: float = 0.10
    state_alias_cosine_margin: float = 0.20

    # Per-sample categorical modality dropout used only while training. These
    # probabilities are mutually exclusive and must sum to at most one.
    drop_external_camera_prob: float = 0.0
    drop_wrist_camera_prob: float = 0.0
    drop_all_vision_prob: float = 0.0
    drop_state_prob: float = 0.0

    # Force/torque modality (image policies, transformer head)
    # ---------------------------------------------------------------------
    # When enabled, a per-step window of wrench (force+torque) samples is encoded
    # by a small 1D-CNN (ForceWindowEncoder) and appended as extra context
    # token(s) to the transformer action decoder's cross-attention input.
    # The force feature must be provided by the dataset as a per-step window of
    # shape (W_f, force_dim) under the feature key "force".
    use_force: bool = False
    force_dim: int = 6
    force_window: int = 64
    force_encoder_hidden: int = 64
    force_encoder_layers: int = 2
    force_encoder_kernel_size: int = 5
    force_num_tokens: int = 1
    force_dropout: float = 0.0
