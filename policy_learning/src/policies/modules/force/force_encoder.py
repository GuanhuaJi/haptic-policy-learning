#!/usr/bin/env python
"""Force/torque history-window encoder.

Encodes a short temporal window of wrench (force+torque) samples into one (or a
few) context token(s) suitable for appending to the transformer action decoder's
cross-attention context.

Why a window and not a single timestep:
    Force is a high-frequency, transient signal — the useful information (contact
    onset, slip, rate-of-change) lives in its short-time dynamics, which a single
    sample cannot represent. A small 1D-CNN over the time axis captures both the
    magnitude and the rate of change of the contact signal.

The input window is expected to already be normalized by the data processor
(per-channel z-score), so this module does not re-normalize the raw scale.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor


class ForceWindowEncoder(nn.Module):
    """(B, W_f, force_dim) -> (B, num_tokens, out_dim).

    Args:
        force_dim: per-sample wrench dimension (6 = force xyz + torque xyz).
        window: number of samples in the force window (W_f). Informational only;
            the module is agnostic to the exact length thanks to adaptive pooling.
        hidden: hidden channel width of the 1D-CNN.
        out_dim: output token dimension; should match the decoder's context_dim.
        num_layers: number of Conv1d->GroupNorm->Mish blocks.
        kernel_size: temporal kernel size (odd; padded to preserve length).
        num_tokens: number of context tokens produced per step.
        dropout: dropout applied to the pooled feature before projection.
    """

    def __init__(
        self,
        *,
        force_dim: int = 6,
        window: int = 64,
        hidden: int = 64,
        out_dim: int = 64,
        num_layers: int = 2,
        kernel_size: int = 5,
        num_tokens: int = 1,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.force_dim = int(force_dim)
        self.window = int(window)
        self.hidden = int(hidden)
        self.out_dim = int(out_dim)
        self.num_tokens = int(num_tokens)
        if self.force_dim <= 0 or self.num_tokens <= 0 or self.out_dim <= 0:
            raise ValueError("force_dim, num_tokens, out_dim must be positive")

        layers: list[nn.Module] = []
        c_in = self.force_dim
        for _ in range(int(num_layers)):
            layers.extend(
                [
                    nn.Conv1d(c_in, self.hidden, kernel_size=kernel_size, padding=kernel_size // 2),
                    nn.GroupNorm(min(8, self.hidden), self.hidden),
                    nn.Mish(),
                ]
            )
            c_in = self.hidden
        self.conv = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.drop = nn.Dropout(float(dropout))
        self.proj = nn.Linear(self.hidden, self.out_dim * self.num_tokens)
        # Learnable per-token type embedding so the decoder can tell force tokens
        # apart from image context tokens.
        self.type_emb = nn.Parameter(torch.randn(1, self.num_tokens, self.out_dim) * 0.02)

    def forward(self, force_window: Tensor) -> Tensor:
        """force_window: (B, W_f, force_dim) -> (B, num_tokens, out_dim)."""
        if force_window.ndim != 3:
            raise ValueError(
                f"Expected force_window of shape (B, W_f, force_dim), got {tuple(force_window.shape)}"
            )
        if int(force_window.shape[-1]) != self.force_dim:
            raise ValueError(
                f"force_dim mismatch: encoder expects {self.force_dim}, got {int(force_window.shape[-1])}"
            )
        B = int(force_window.shape[0])
        x = force_window.transpose(1, 2)  # (B, force_dim, W_f)
        x = self.conv(x)  # (B, hidden, W_f)
        x = self.pool(x).squeeze(-1)  # (B, hidden)
        x = self.drop(x)
        tokens = self.proj(x).reshape(B, self.num_tokens, self.out_dim)  # (B, Tq, out_dim)
        return tokens + self.type_emb
