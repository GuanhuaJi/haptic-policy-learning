"""ActionCodec2 (official actioncodec2 v0.1.0 ProfileTrainer) fitted on the TRAIN chunks with the released EEF profile.

Input per chunk (16 x 7, physical units, one chunk at a time from the zero pose as in LIBERO c20n_chunk):
  [position - dataset mid (m) | rotation vector (0, 0, yaw - mid yaw) (rad) | gripper 0/1]
The 8-D action stores (qx, qy, qz, qw) with qx = qy = 0 (yaw only), so the rotation vector is exact; decode maps the
rotation vector back to (0, 0, sin(yaw / 2), cos(yaw / 2)).
Profile = third_party/data/hf_actioncodec2/.../profiles/eef/config.yaml (translation_m additive, orientation_so3
rotation_vector, gripper order 0), with: primitive_selection 'nearest' (as our LIBERO / ArmTrack fits), order_1 bounds
from the official analyze_trajectories on the train corpus, and the translation / rotation distortion limits scaled by
one factor k from the released 5 mm / 0.02 rad (gripper 0.5 kept). k is rate-matched: mean train stream length closest
to 30 tokens among feasible fits (BSplineEncoder ArmTrack / WriteTrack rule).
Run in the ACodec2 env (BSplineEncoder third_party/scripts/env_ac2.sh): "$AC2_PY" asat/build_acodec2.py
Reads runs/asat_reps/<group>/{raw,index}.npz (build_fixed_reps.py); writes acodec2.npz, acodec2_tokenizer/, report.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import time

import numpy as np
import yaml

import chunks as C

ap = argparse.ArgumentParser()
ap.add_argument("--ks", default="0.02,0.04,0.06,0.1,0.15,0.2,0.3,0.5,1.0")
ap.add_argument("--target", type=float, default=30.0)
ap.add_argument("--threads", type=int, default=16)
args = ap.parse_args()

from actioncodec2.core.backends.actioncodec2.configuration import ActionCodec2Config  # noqa: E402
from actioncodec2.core.backends.actioncodec2.stats import analyze_trajectories  # noqa: E402
from actioncodec2.core.backends.actioncodec2.training import ProfileTrainer  # noqa: E402

TEMPLATE = os.path.join(os.environ["AC2_ARTIFACT"], "variants/paper-o1-5mm-4k-2bin-1p2ms/profiles/eef/config.yaml")
OUT = C.ROOT / "runs/asat_reps" / C.GROUP
idx = np.load(OUT / "index.npz")
lo, hi, val = idx["lo"], idx["hi"], idx["val"]
raw = C.denormalize(np.load(OUT / "raw.npz")["x"].astype(np.float64), lo, hi)      # (N, 16, 8) physical
mid = (lo + hi) / 2.0
yaw_mid = 0.5 * (C.yaw(raw[..., 3:7]).min() + C.yaw(raw[..., 3:7]).max())


def to7(a):
    y = C.yaw(a[..., 3:7]) - yaw_mid
    z = np.zeros_like(y)
    return np.concatenate([a[..., :3] - mid[:3], np.stack([z, z, y], -1), a[..., 7:8]], -1).astype(np.float32)


def to8(b):
    y = b[..., 5] + yaw_mid
    z = np.zeros_like(y)
    q = np.stack([z, z, np.sin(y / 2), np.cos(y / 2)], -1)
    return np.concatenate([b[..., :3] + mid[:3], q, b[..., 6:7]], -1)


X = to7(raw)
assert np.abs(to8(X) - raw).max() < 1e-5, np.abs(to8(X) - raw).max()
TR = X[~val]
with open(TEMPLATE) as fh:
    TPL = yaml.safe_load(fh)


def config(k, bounds=None):
    c = copy.deepcopy(TPL)
    comp = c["physical"]["components"]
    assert comp["translation_m"]["distortion_limit"] == 0.005 and comp["orientation_so3"]["distortion_limit"] == 0.02
    for name, base in (("translation_m", 0.005), ("orientation_so3", 0.02)):
        comp[name]["distortion_limit"] = float(base * k)
        comp[name]["primitive_selection"] = "nearest"
        if bounds is not None:
            s = comp[name]["dims"]["start"], comp[name]["dims"]["stop"]
            comp[name]["constraints"]["order_1"] = {"min": bounds["min"][s[0]:s[1]], "max": bounds["max"][s[0]:s[1]]}
    return c


st = analyze_trajectories((TR[i] for i in range(len(TR))), dimension=7, config=ActionCodec2Config.from_dict(config(1.0)),
                          quantile_sample_size=4096)
bounds = {m: [None if getattr(st.order_1[i], m) is None else float(getattr(st.order_1[i], m)) for i in range(6)]
          for m in ("minimum", "maximum")}                       # dims 0-5; the order-0 gripper has no order_1
bounds = {"min": bounds["minimum"], "max": bounds["maximum"]}
inc = np.diff(TR.astype(np.float64), axis=1, prepend=0.0)
print("order_1 bounds", bounds, "numpy check min", inc.min((0, 1)).round(6).tolist(), "max", inc.max((0, 1)).round(6).tolist())


def fit(k):
    cfg = ActionCodec2Config.from_dict(config(k, bounds))
    proc, report = ProfileTrainer(cfg).fit((TR[i] for i in range(len(TR))), threads=args.threads, batch_size=4096)
    return proc, report


rows = []
for k in [float(v) for v in args.ks.split(",")]:
    t0 = time.time()
    try:
        proc, _ = fit(k)
        L = np.array([len(s) for s in proc.encode_batch(TR)])
        rows.append(dict(k=k, tol_mm=5 * k, tol_rad=0.02 * k, mean=float(L.mean()), p99=float(np.percentile(L, 99)),
                         max=int(L.max()), s=round(time.time() - t0, 1)))
    except Exception as e:
        rows.append(dict(k=k, error=repr(e)[:300]))
    print(rows[-1], flush=True)
ok = [r for r in rows if "mean" in r]
best = min(ok, key=lambda r: abs(r["mean"] - args.target))
proc, report = fit(best["k"])
proc.save_pretrained(OUT / "acodec2_tokenizer")
streams = proc.encode_batch(X)
lens = np.array([len(s) for s in streams], np.int32)
ids = np.full((len(X), lens.max()), -1, np.int32)
for i, s in enumerate(streams):
    ids[i, :len(s)] = s
dec = to8(np.asarray(proc.decode_batch(streams), np.float64))
np.savez(OUT / "acodec2.npz", ids=ids, lengths=lens, k=best["k"], vocab=int(proc.vocab_size) if hasattr(proc, "vocab_size") else -1)
rep = dict(template=TEMPLATE, input="pos - mid (m) | rotvec (0,0,yaw - yaw_mid) | gripper", mid=mid.tolist(),
           yaw_mid=float(yaw_mid), bounds_order1=bounds, sweep=rows, chosen=best,
           tokens_all=dict(mean=float(lens.mean()), p99=float(np.percentile(lens, 99)), max=int(lens.max())),
           tokens_val_mean=float(lens[val].mean()), recon=C.errors(dec, raw), recon_val=C.errors(dec[val], raw[val]),
           fingerprint=getattr(proc, "artifact_fingerprint", None))
(OUT / "report_acodec2.json").write_text(json.dumps(rep, indent=1, default=str))
print(json.dumps({k: v for k, v in rep.items() if k not in ("sweep", "bounds_order1")}, indent=1, default=str))
