"""Fixed (no fitting) chunk representations for every training/validation frame -> runs/asat_reps/<group>/.

  raw       (N, 16, 8) float  minmax-normalized chunk in [-1, 1] (full 8-D action, the policy's target space)
  bin       (N, 96) int       1024 uniform bins on [-1, 1] per step and ACTIVE dim (step-major), as ArmTrack BIN
  beast     (N, 11, 6) float + (N, 66) int   double-clamped uniform cubic, span 2, ridge fit; 1024 bins per dim
  asat      (N, 11, 6) float + (N, 66) int   left-clamped uniform cubic, span 2, extended fit (22 steps); 1024 bins
Token reps use the 6 ACTIVE dims (x, y, z, qz, qw, gripper); qx = qy = 0 are restored by chunks.from_active on decode.
Bins use ArmTrack's rule ids = rint((clip(c, -1, 1) + 1) / 2 * 1023). Writes <rep>.npz, index.npz, report_fixed.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import chunks as C

NB = 1024
HERE = Path(__file__).resolve().parent


def quantize(c):
    return np.rint((np.clip(c, -1, 1) + 1.0) * 0.5 * (NB - 1)).astype(np.int32)


def dequantize(ids):
    return ids.astype(np.float64) / (NB - 1) * 2.0 - 1.0


def main(group: str = C.GROUP) -> None:
    out = C.ROOT / "runs/asat_reps" / group
    out.mkdir(parents=True, exist_ok=True)
    d = C.build(group)
    M = np.load(HERE / "spline_mats_h16_span2.npz")
    x, xe, raw, lo, hi = d["chunks"].astype(np.float64), d["ext"].astype(np.float64), d["raw"], d["lo"], d["hi"]
    N, H, _ = x.shape
    np.savez(out / "index.npz", demo=d["demo"], start=d["start"], val=d["val"], keys=np.array(d["keys"]), lo=lo, hi=hi,
             active=np.array(C.ACTIVE))
    phys = lambda xa: C.denormalize(C.from_active(xa), lo, hi)       # active dims -> full 8-D physical action
    xa, xea = C.to_active(x), C.to_active(xe)
    A = xa.shape[-1]
    assert np.allclose(C.from_active(xa), x)
    rep = {}

    np.savez(out / "raw.npz", x=x.astype(np.float32))
    rep["raw"] = dict(tokens=None, **C.errors(phys(xa), raw))

    ids = quantize(xa).reshape(N, H * A)
    np.savez(out / "bin.npz", ids=ids, vocab=NB, active=np.array(C.ACTIVE))
    rep["bin"] = dict(tokens=H * A, **C.errors(phys(dequantize(ids).reshape(N, H, A)), raw))

    for name, enc, src in (("beast", M["beast_M"], xa), ("asat", M["asat_M_ext"], xea)):
        B = M[f"{name}_B"]
        c = np.einsum("kw,nwa->nka", enc, src)                      # (N, 11, 6) control points
        t = quantize(c).reshape(N, -1)
        np.savez(out / f"{name}.npz", ctrl=c.astype(np.float32), ids=t, vocab=NB, B=B, M=enc, active=np.array(C.ACTIVE))
        rep[f"{name}_cont"] = dict(tokens=None, **C.errors(phys(np.einsum("hk,nka->nha", B, c)), raw))
        cq = dequantize(t).reshape(c.shape)
        rep[name] = dict(tokens=t.shape[1], **C.errors(phys(np.einsum("hk,nka->nha", B, cq)), raw))
        if name == "asat":                                          # left clamp: C(0) = P1 exactly
            assert np.allclose(np.einsum("hk,nka->nha", B, c)[:, 0], c[:, 0])

    meta = dict(group=group, N=int(N), N_train=int((~d["val"]).sum()), N_val=int(d["val"].sum()), H=H, action_dim=8,
                active_dims=C.ACTIVE,
                demos=len(d["keys"]), lo=lo.tolist(), hi=hi.tolist(), note="errors over all frames; physical units")
    (out / "report_fixed.json").write_text(json.dumps(dict(meta=meta, reps=rep), indent=1))
    print(json.dumps(meta))
    for k, v in rep.items():
        print(f"{k:11s}", {a: (round(b, 4) if isinstance(b, float) else b) for a, b in v.items()})


if __name__ == "__main__":
    main()
