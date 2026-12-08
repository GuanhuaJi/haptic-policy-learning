"""Spline matrices for the FANUC chunk (H = 16 steps at 10 Hz, knot spacing 2 steps -> 11 control points).

Same rules as ArmTrack's armtrack/spline_mats.npz (BSplineEncoder EXP/ArmTrack, H = 20, span 2, 13 control points):
  asat_*  : canonical BSplineEncoder src/spline_encoder UniformLeftBSplineConfig (cubic, left clamp, uniform span 2,
            regularization 1e-4); asat_M_ext = TrackingSim extended fit (uniform_left_extended_double_fit_v1, window
            H + 3 * span = 22 steps, end padded by the caller); asat_B = basis at steps 0..H-1.
  beast_* : BEAST double-clamped uniform cubic on [0, H], interior knots every 2 steps, ridge fit (1e-4) on steps
            0..H with the last step repeated once.
The rules are first checked against ArmTrack's H = 20 file. Run with an env that has scipy + BSplineEncoder/src:
    python asat/make_spline_mats.py --bspline-repo /path/to/BSplineEncoder
"""
import argparse
import os
import sys

import numpy as np
from scipy.interpolate import BSpline

ap = argparse.ArgumentParser()
ap.add_argument("--bspline-repo", required=True)
ap.add_argument("--H", type=int, default=16)
ap.add_argument("--span", type=int, default=2)
args = ap.parse_args()
sys.path.insert(0, os.path.join(args.bspline_repo, "src"))
from spline_encoder import UniformLeftBSplineConfig, create_encoder  # noqa: E402


def bas(kn, t, n):
    return np.stack([np.nan_to_num(BSpline(kn, np.eye(n)[i], 3, extrapolate=False)(t)) for i in range(n)], 1)


def asat(H, span, ext):
    n = H // span + 3
    kw = dict(action_dim=1, chunk_size=H, frequency_hz=float(H), degree=3, num_basis=n, span_length_steps=span,
              vocab_size=256, regularization=1e-4)
    if ext:
        kw["implementation_version"] = "uniform_left_extended_double_fit_v1"
    enc = create_encoder(UniformLeftBSplineConfig(**kw))
    W = int(getattr(enc.config, "fitting_chunk_size", H)) if ext else H
    M = np.stack([enc.fit_control_points(np.eye(W)[:, j:j + 1])[:, 0] for j in range(W)], 1)
    return M, np.asarray(enc.basis), np.asarray(enc.knots)


def beast(H, span):
    n = H // span + 3
    kn = np.concatenate([np.zeros(3), np.arange(0, H + 1e-9, span), np.full(3, H)])
    t = np.minimum(np.arange(H + 1, dtype=float), H - 1e-12)
    Bd = bas(kn, t, n)
    P = np.zeros((H + 1, H)); P[:H, :H] = np.eye(H); P[H, H - 1] = 1
    M = np.linalg.solve(Bd.T @ Bd + 1e-4 * np.eye(n), Bd.T @ P)
    return M, bas(kn, np.arange(H, dtype=float), n), kn


ref = np.load(os.path.join(args.bspline_repo, "EXP/ArmTrack/armtrack/spline_mats.npz"))
M, B, k = asat(20, 2, False); assert np.abs(M - ref["asat_M"]).max() < 1e-9 and np.abs(B - ref["asat_B"]).max() < 1e-12
Me, _, _ = asat(20, 2, True); assert np.abs(Me - ref["asat_M_ext"]).max() < 1e-9
Mb, Bb, kb = beast(20, 2); assert np.abs(Mb - ref["beast_M"]).max() < 1e-9 and np.abs(Bb - ref["beast_B"]).max() < 1e-12
print("H=20 rules reproduce ArmTrack's spline_mats.npz")

H, S = args.H, args.span
M, B, k = asat(H, S, False)
Me, Be, ke = asat(H, S, True)
assert np.allclose(B, Be) and np.allclose(k, ke)
Mb, Bb, kb = beast(H, S)
out = dict(asat_M=M, asat_B=B, asat_knots=k, asat_M_ext=Me, beast_M=Mb, beast_B=Bb, beast_knots=kb, H=H, span=S)
path = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"spline_mats_h{H}_span{S}.npz")
np.savez(path, **out)
t = np.arange(Me.shape[1], dtype=float); poly = 0.3 + 0.02 * t - 0.001 * t ** 2 + 2e-5 * t ** 3
print(path, {k_: np.shape(v) for k_, v in out.items()}, "asat knots", k, "beast knots", kb,
      "cubic reproduction (ext fit)", np.abs(B @ (Me @ poly) - poly[:H]).max())
