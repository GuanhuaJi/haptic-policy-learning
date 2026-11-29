"""Encoders for a fixed window of proprioceptive robot states."""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn
from torch import Tensor


class StateHistoryEncoder(nn.Module):
    """Compress an ordered ``(B, T, state_dim)`` history into one vector.

    ``lstm`` is the preferred mode for motion history because it shares weights
    across time and explicitly preserves ordering. ``mlp`` is provided as a
    useful order-sensitive baseline over the same fixed-length input window.
    """

    def __init__(
        self,
        *,
        state_dim: int,
        history_steps: int,
        output_dim: int,
        encoder_type: Literal["lstm", "mlp"],
        hidden_dim: int = 256,
        num_layers: int = 1,
        dropout: float = 0.0,
        relative_history: bool = False,
    ) -> None:
        super().__init__()
        if state_dim <= 0 or history_steps <= 0 or output_dim <= 0 or hidden_dim <= 0:
            raise ValueError("state_dim, history_steps, output_dim, and hidden_dim must be positive")
        if num_layers <= 0:
            raise ValueError("num_layers must be positive")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

        self.state_dim = int(state_dim)
        self.history_steps = int(history_steps)
        self.output_dim = int(output_dim)
        self.encoder_type = encoder_type
        self.hidden_dim = int(hidden_dim)
        self.relative_history = bool(relative_history)
        if self.relative_history and encoder_type != "lstm":
            raise ValueError("relative_history is supported only for the LSTM encoder")

        if encoder_type == "lstm":
            temporal_input_dim = self.state_dim * 2 if self.relative_history else self.state_dim
            self.temporal = nn.LSTM(
                input_size=temporal_input_dim,
                hidden_size=self.hidden_dim,
                num_layers=int(num_layers),
                batch_first=True,
                dropout=float(dropout) if num_layers > 1 else 0.0,
            )
            output_input_dim = self.hidden_dim + self.state_dim if self.relative_history else self.hidden_dim
            self.output = nn.Sequential(
                nn.LayerNorm(output_input_dim),
                nn.Linear(output_input_dim, self.output_dim),
            )
        elif encoder_type == "mlp":
            flat_dim = self.history_steps * self.state_dim
            layers: list[nn.Module] = [
                nn.Linear(flat_dim, int(hidden_dim)),
                nn.SiLU(),
            ]
            if dropout > 0:
                layers.append(nn.Dropout(float(dropout)))
            for _ in range(num_layers - 1):
                layers.extend([nn.Linear(int(hidden_dim), int(hidden_dim)), nn.SiLU()])
                if dropout > 0:
                    layers.append(nn.Dropout(float(dropout)))
            layers.append(nn.Linear(int(hidden_dim), self.output_dim))
            self.network = nn.Sequential(*layers)
        else:
            raise ValueError(f"Unknown state history encoder type: {encoder_type!r}")

    def _validate_history(self, state_history: Tensor) -> None:
        if state_history.ndim != 3:
            raise ValueError(
                "state_history must have shape (B, history_steps, state_dim), "
                f"got {tuple(state_history.shape)}"
            )
        if tuple(state_history.shape[1:]) != (self.history_steps, self.state_dim):
            raise ValueError(
                "state_history shape mismatch: expected "
                f"(*, {self.history_steps}, {self.state_dim}), got {tuple(state_history.shape)}"
            )

    def encode_components(self, state_history: Tensor) -> tuple[Tensor, Tensor | None]:
        """Return the policy embedding and the temporal bottleneck.

        The relative LSTM receives both state relative to the newest observation
        and first differences. The newest absolute state is concatenated only
        after temporal compression so the LSTM bottleneck cannot solve its
        auxiliary task by copying the current pose.
        """

        self._validate_history(state_history)

        if self.encoder_type == "lstm":
            # RobotProcessor already normalizes each state channel. Avoid a
            # per-frame LayerNorm here because it can erase absolute pose shifts.
            temporal_input = state_history
            if self.relative_history:
                latest = state_history[:, -1]
                relative = state_history - latest.unsqueeze(1)
                delta = torch.zeros_like(state_history)
                delta[:, 1:] = state_history[:, 1:] - state_history[:, :-1]
                temporal_input = torch.cat([relative, delta], dim=-1)
            _, (hidden, _) = self.temporal(temporal_input)
            trajectory = hidden[-1]
            output_input = (
                torch.cat([trajectory, state_history[:, -1]], dim=-1)
                if self.relative_history
                else trajectory
            )
            return self.output(output_input), trajectory
        return self.network(state_history.flatten(start_dim=1)), None

    def forward(self, state_history: Tensor) -> Tensor:
        embedding, _ = self.encode_components(state_history)
        return embedding
