"""Real-time chunking (RTC) hand-offs for asynchronous execution.

The client executes chunk A while the next chunk B is inferred from the observation taken when A's step `start` was
about to be executed; `delay` = steps that will run during inference (committed). B[0] corresponds to A[start].
  asat (AR / FM)  subdivision: the executing left-clamped spline is re-anchored at `start` (knot insertion, done here as
                  an exact least-squares refit of the curve on the region the first m rows determine; exact when
                  `start` is a knot, i.e. even), m = ceil(delay / span) + 3 rows = the committed spans + the cubic's
                  boundary support (paper Sec. III-C); AR: their tokens are forced; FM: Pi-GDM guidance toward these
                  rows with a hard 0/1 mask (no soft conditioning).
  beast (AR)      BEAST's own reuse: the control rows shifted by floor(start / span) (exact for even start).
  bin (AR)        the committed steps' tokens are forced.
  fm_raw          RTC of Black et al. (2025): Pi-GDM guidance toward A[start:] with soft-masked weights (1 on the
                  committed steps, exponential decay over the rest of A's overlap), guidance weight capped at beta = 5.
  fast / acodec2 / oat  no temporally local tokens: no RTC (naive async).
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
import torch
from scipy.interpolate import BSpline

DEGREE = 3


def prefix_rows(delay: int, span: int = 2) -> int:
    return int(math.ceil(max(1, delay) / span)) + DEGREE


@lru_cache(maxsize=64)
def asat_handoff_matrix(knots: tuple, n_ctrl: int, start: int, m: int, span: int = 2, per_span: int = 40):
    """(m, n_ctrl) T such that T @ old_ctrl = the first m control points of the left-clamped uniform spline that starts
    at `start` and follows the old curve on [start, start + span * (m - DEGREE)]. Returns (T, residual)."""
    kn = np.asarray(knots, float)
    end = start + span * (m - DEGREE)
    tau = np.linspace(start, end, per_span * (m - DEGREE) + 1)
    tau[-1] = np.nextafter(end, start)
    old = np.stack([np.nan_to_num(BSpline(kn, np.eye(n_ctrl)[i], DEGREE, extrapolate=False)(tau)) for i in range(n_ctrl)], 1)
    new_kn = np.concatenate([np.zeros(DEGREE), np.arange(0, span * (n_ctrl + 1) + 1e-9, span)])[: n_ctrl + DEGREE + 1]
    new = np.stack([np.nan_to_num(BSpline(new_kn, np.eye(n_ctrl)[i], DEGREE, extrapolate=False)(tau - start))
                    for i in range(n_ctrl)], 1)[:, :m]
    T, *_ = np.linalg.lstsq(new, old, rcond=None)                  # new[:, :m] @ T == old (as operators)
    resid = float(np.abs(new @ T - old).max())
    return T, resid


def asat_prefix(prev_ctrl: np.ndarray, knots: np.ndarray, start: int, delay: int, span: int = 2):
    """prev_ctrl (n_ctrl, A) -> (rows (m, A), residual) or (None, None) if the old curve does not cover the region."""
    n = prev_ctrl.shape[0]
    m = prefix_rows(delay, span)
    if start + span * (m - DEGREE) > span * (n - DEGREE):          # old curve is defined on [0, span * (n - 3)]
        m = (span * (n - DEGREE) - start) // span + DEGREE
        if m <= DEGREE:
            return None, None
    T, resid = asat_handoff_matrix(tuple(np.asarray(knots, float)), n, int(start), int(m), span)
    return T @ prev_ctrl, resid


def beast_prefix(prev_ctrl: np.ndarray, start: int, delay: int, span: int = 2):
    k = int(start) // span
    m = min(prefix_rows(delay, span), prev_ctrl.shape[0] - k)
    return (prev_ctrl[k:k + m], k * span == start) if m > 0 else (None, None)


def rtc_weights(horizon: int, start: int, delay: int) -> np.ndarray:
    """Black et al. soft mask over the new chunk: 1 on the committed steps, exponential decay over the remaining overlap
    with the previous chunk (H - start steps), 0 after."""
    overlap = horizon - start
    w = np.zeros(horizon)
    for i in range(horizon):
        if i < min(delay, overlap):
            w[i] = 1.0
        elif i < overlap:
            c = (overlap - i) / (overlap - delay + 1)
            w[i] = c * (math.e ** c - 1) / (math.e - 1)
    return w


def euler_flow(model, global_cond: dict, noise: torch.Tensor, flow_algo, *, target: torch.Tensor | None = None,
               weights: torch.Tensor | None = None, beta: float = 5.0) -> torch.Tensor:
    """RoboPolicy's Euler sampler (linear path, t: 0 noise -> 1 data, flow_algo's step count and velocity clamp), with
    optional Pi-GDM guidance toward `target` (RTC, Black et al. 2025: v += min(beta, (1-t) / (t r_t^2)) *
    J^T diag(W) (target - x1_hat), x1_hat = x + (1 - t) v, r_t^2 = (1-t)^2 / (t^2 + (1-t)^2); W per horizon row).
    Without a target it is the plain sampler."""
    steps = int(flow_algo.config.num_inference_steps)
    clamp = getattr(flow_algo.config, "velocity_clamp", None)
    ts = torch.linspace(0.0, 1.0, steps + 1, device=noise.device, dtype=noise.dtype)
    x = noise
    for i in range(steps):
        t, dt = ts[i], ts[i + 1] - ts[i]
        tb = torch.full((x.shape[0],), float(t), device=x.device, dtype=x.dtype)
        if target is not None:
            with torch.enable_grad():
                xg = x.detach().requires_grad_(True)
                v = model(xg, tb, global_cond)
                x1 = xg + (1 - t) * v
                err = (target - x1) * weights[None, :, None]
                g, = torch.autograd.grad(x1, xg, grad_outputs=err)
            tf = float(t)
            r2 = (1 - tf) ** 2 / (tf ** 2 + (1 - tf) ** 2)
            scale = beta if tf == 0 else min(beta, (1 - tf) / (tf * r2))
            v = v.detach() + scale * g
        else:
            v = model(x, tb, global_cond)
        if clamp is not None:
            v = torch.clamp(v, -clamp, clamp)
        x = x + dt * v
    return x
