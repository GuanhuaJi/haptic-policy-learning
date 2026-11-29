"""Tests for ordered proprioceptive history conditioning."""

import pytest
import torch

from policies.modules.policy_head.transformer import (
    TransformerActionDecoder,
    TransformerActionDecoderConfig,
)
from policies.modules.state.history_encoder import StateHistoryEncoder
from policies.policies.flow_policy_config import AttentionModelConfig
from policies.policies.flow_policy_transformer import FlowMatchingTransformerAttentionNetwork


@pytest.mark.parametrize("encoder_type", ["lstm", "mlp"])
def test_state_history_encoder_shape_and_gradient(encoder_type: str) -> None:
    encoder = StateHistoryEncoder(
        state_dim=9,
        history_steps=20,
        output_dim=32,
        encoder_type=encoder_type,
        hidden_dim=24,
        num_layers=2,
        dropout=0.1,
    )
    history = torch.randn(3, 20, 9, requires_grad=True)
    output = encoder(history)

    assert output.shape == (3, 32)
    output.square().mean().backward()
    assert history.grad is not None
    assert torch.isfinite(history.grad).all()


@pytest.mark.parametrize("encoder_type", ["lstm", "mlp"])
def test_state_history_encoder_is_order_sensitive(encoder_type: str) -> None:
    torch.manual_seed(7)
    encoder = StateHistoryEncoder(
        state_dim=3,
        history_steps=20,
        output_dim=16,
        encoder_type=encoder_type,
        hidden_dim=12,
    ).eval()
    history = torch.arange(60, dtype=torch.float32).reshape(1, 20, 3)

    forward = encoder(history)
    backward = encoder(history.flip(dims=(1,)))

    assert not torch.allclose(forward, backward)


def test_state_history_encoder_rejects_wrong_window() -> None:
    encoder = StateHistoryEncoder(
        state_dim=9,
        history_steps=20,
        output_dim=32,
        encoder_type="lstm",
    )
    with pytest.raises(ValueError, match="shape mismatch"):
        encoder(torch.randn(2, 19, 9))


def test_relative_lstm_exposes_trajectory_and_exact_parameter_count() -> None:
    encoder = StateHistoryEncoder(
        state_dim=9,
        history_steps=20,
        output_dim=256,
        encoder_type="lstm",
        hidden_dim=24,
        relative_history=True,
    )
    history = torch.randn(4, 20, 9, requires_grad=True)
    embedding, trajectory = encoder.encode_components(history)

    assert embedding.shape == (4, 256)
    assert trajectory is not None
    assert trajectory.shape == (4, 24)
    assert sum(p.numel() for p in encoder.parameters()) == 12_994
    (embedding.square().mean() + trajectory.square().mean()).backward()
    assert history.grad is not None
    assert torch.isfinite(history.grad).all()


def test_relative_history_requires_lstm() -> None:
    with pytest.raises(ValueError, match="supported only for the LSTM"):
        StateHistoryEncoder(
            state_dim=9,
            history_steps=20,
            output_dim=32,
            encoder_type="mlp",
            relative_history=True,
        )


@pytest.mark.parametrize("encoder_type", ["mean", "lstm", "mlp"])
def test_transformer_decoder_accepts_configured_state_encoder(encoder_type: str) -> None:
    decoder = TransformerActionDecoder(
        action_dim=7,
        horizon=4,
        context_dim=16,
        robot_state_dim=9,
        config=TransformerActionDecoderConfig(
            d_model=32,
            n_layers=1,
            n_heads=4,
            ff_dim=64,
            time_embed_dim=16,
        ),
        n_obs_steps=20,
        state_encoder_type=encoder_type,
        state_encoder_hidden_dim=24,
    )
    output = decoder(
        torch.randn(2, 4, 7),
        torch.rand(2),
        context=torch.randn(2, 3, 16),
        robot_state=torch.randn(2, 20, 9),
    )

    assert output.shape == (2, 4, 7)


def test_mean_encoder_keeps_legacy_state_proj_keys() -> None:
    decoder = TransformerActionDecoder(
        action_dim=7,
        horizon=4,
        context_dim=16,
        robot_state_dim=9,
        config=TransformerActionDecoderConfig(
            d_model=32,
            n_layers=1,
            n_heads=4,
            ff_dim=64,
            time_embed_dim=16,
        ),
        n_obs_steps=2,
        state_encoder_type="mean",
    )
    keys = decoder.state_dict().keys()
    assert "state_proj.weight" in keys
    assert "state_proj.bias" in keys


def test_policy_allows_state_and_image_windows_to_differ(monkeypatch: pytest.MonkeyPatch) -> None:
    class DummyImageEncoder(torch.nn.Module):
        model_dim = 8
        feature_map_hw = (1, 2)

        def __init__(self, *args, **kwargs) -> None:
            super().__init__()

        def forward(self, images: torch.Tensor, *, output: str) -> torch.Tensor:
            assert output == "patch"
            return images.new_zeros((images.shape[0], 2, self.model_dim), dtype=torch.float32)

    monkeypatch.setattr(
        "policies.policies.flow_policy_transformer.DinoImageEncoder", DummyImageEncoder
    )
    cfg = AttentionModelConfig(
        pooled_dim=8,
        fusion_num_layers=1,
        fusion_num_heads=2,
        fusion_ff_dim=16,
        transformer_context_dim=8,
        transformer_d_model=16,
        transformer_n_layers=1,
        transformer_n_heads=2,
        transformer_ff_dim=32,
        transformer_time_embed_dim=8,
        state_encoder_type="lstm",
        state_encoder_hidden_dim=12,
    )
    model = FlowMatchingTransformerAttentionNetwork(
        action_dim=7,
        horizon=4,
        robot_state_dim=9,
        n_obs_steps=20,
        n_image_obs_steps=2,
        num_cameras=2,
        num_objects=1,
        num_containers=1,
        config=cfg,
    )

    cond = model.encode_observations(
        robot_state=torch.randn(3, 20, 9),
        images=torch.zeros(3, 2, 2, 3, 16, 16, dtype=torch.uint8),
        task_indices=torch.zeros(3, 2, dtype=torch.long),
    )

    assert cond["robot_state"].shape == (3, 20, 9)
    assert cond["context"].shape == (3, 8, 8)


def test_relative_state_auxiliary_losses_and_modality_dropout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class DummyImageEncoder(torch.nn.Module):
        model_dim = 8
        feature_map_hw = (1, 2)

        def __init__(self, *args, **kwargs) -> None:
            super().__init__()

        def forward(self, images: torch.Tensor, *, output: str) -> torch.Tensor:
            assert output == "patch"
            return images.new_zeros((images.shape[0], 2, self.model_dim), dtype=torch.float32)

    monkeypatch.setattr(
        "policies.policies.flow_policy_transformer.DinoImageEncoder", DummyImageEncoder
    )
    cfg = AttentionModelConfig(
        pooled_dim=8,
        fusion_num_layers=1,
        fusion_num_heads=2,
        fusion_ff_dim=16,
        transformer_context_dim=8,
        transformer_d_model=16,
        transformer_n_layers=1,
        transformer_n_heads=2,
        transformer_ff_dim=32,
        transformer_time_embed_dim=8,
        state_encoder_type="lstm",
        state_encoder_hidden_dim=6,
        state_encoder_relative_history=True,
        state_trajectory_aux_weight=0.1,
        state_trajectory_lags=(1, 3),
        state_alias_aux_weight=0.05,
        drop_external_camera_prob=1.0,
    )
    model = FlowMatchingTransformerAttentionNetwork(
        action_dim=7,
        horizon=4,
        robot_state_dim=9,
        n_obs_steps=4,
        n_image_obs_steps=2,
        num_cameras=2,
        num_objects=1,
        num_containers=1,
        config=cfg,
    ).train()

    state = torch.randn(5, 4, 9, requires_grad=True)
    actions = torch.randn(5, 4, 7)
    trajectory_loss, alias_loss = model._trajectory_auxiliary_losses(state, actions)
    assert trajectory_loss.ndim == 0 and torch.isfinite(trajectory_loss)
    assert alias_loss.ndim == 0 and torch.isfinite(alias_loss)
    (trajectory_loss + alias_loss).backward()
    assert state.grad is not None

    dropped_state, dropped_images = model._apply_training_modality_dropout(
        state.detach(), torch.ones(5, 2, 2, 3, 8, 8)
    )
    assert torch.equal(dropped_state, state.detach())
    assert torch.count_nonzero(dropped_images[:, :, 0]) == 0
    assert torch.count_nonzero(dropped_images[:, :, 1]) > 0

    class DummyFlow:
        @staticmethod
        def compute_loss(*, vector_field_net, x_1, global_cond):
            prediction = vector_field_net(
                torch.zeros_like(x_1), torch.zeros(x_1.shape[0]), global_cond
            )
            return prediction.square().mean()

    state_for_total = torch.randn(5, 4, 9, requires_grad=True)
    total_loss = model.compute_loss(
        actions=actions,
        robot_state=state_for_total,
        images=torch.ones(5, 2, 2, 3, 8, 8),
        task_indices=torch.zeros(5, 2, dtype=torch.long),
        flow_algo=DummyFlow(),
    )
    assert total_loss.ndim == 0 and torch.isfinite(total_loss)
    assert set(model._last_loss_components) == {"flow", "trajectory", "alias", "total"}
    total_loss.backward()
    assert state_for_total.grad is not None
