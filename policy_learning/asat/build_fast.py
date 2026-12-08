"""FAST (official Physical Intelligence processor, BSplineEncoder third_party/ref_code/fast) fitted on the TRAIN chunks.

Rule (as in BSplineEncoder ArmTrack / WriteTrack): BPE vocab 1024, DCT scale rate-matched so the mean number of tokens
per train chunk is closest to 30, among scales whose fit succeeds. Input = minmax chunk in [-1, 1], the 6 active dims
(16 x 6); decode restores qx = qy = 0.
Writes runs/asat_reps/<group>/fast.npz (ids padded with -1, lengths, scale) + fast_tokenizer/ + report_fast.json.
    python asat/build_fast.py --fast-dir /path/to/BSplineEncoder/third_party/ref_code/fast
"""
from __future__ import annotations

import argparse
import json
import sys
import time

import numpy as np

import chunks as C

ap = argparse.ArgumentParser()
ap.add_argument("--fast-dir", required=True)
ap.add_argument("--scales", default="2,5,10,15,20,30,40,60,80,100")
ap.add_argument("--target", type=float, default=30.0)
args = ap.parse_args()
sys.path.insert(0, args.fast_dir)
from processing_action_tokenizer import UniversalActionProcessor  # noqa: E402

out = C.ROOT / "runs/asat_reps" / C.GROUP
d = C.build()
x = C.to_active(d["chunks"].astype(np.float64))                 # 6 active dims; qx = qy = 0 restored on decode
tr = x[~d["val"]]
N, H, A = x.shape


def fit(scale):
    return UniversalActionProcessor.fit(list(tr), scale=scale, vocab_size=1024, time_horizon=H, action_dim=A)


rows = []
for s in [float(v) for v in args.scales.split(",")]:
    t0 = time.time()
    try:
        p = fit(s)
        L = np.array([len(t) for t in p(tr)])
        rows.append(dict(scale=s, mean=float(L.mean()), p99=float(np.percentile(L, 99)), max=int(L.max()),
                         s=round(time.time() - t0, 1)))
    except Exception as e:                                       # e.g. alphabet larger than the vocab
        rows.append(dict(scale=s, error=repr(e)[:200]))
    print(rows[-1], flush=True)
ok = [r for r in rows if "mean" in r]
best = min(ok, key=lambda r: abs(r["mean"] - args.target))
proc = fit(best["scale"])
proc.save_pretrained(out / "fast_tokenizer")
toks = proc(x)
lens = np.array([len(t) for t in toks], np.int32)
ids = np.full((N, lens.max()), -1, np.int32)
for i, t in enumerate(toks):
    ids[i, :len(t)] = t
dec = np.asarray(proc.decode([list(t) for t in toks], time_horizon=H, action_dim=A))
phys = C.denormalize(C.from_active(dec), d["lo"], d["hi"])
np.savez(out / "fast.npz", ids=ids, lengths=lens, scale=best["scale"], vocab=1024, active=np.array(C.ACTIVE))
rep = dict(rule=f"BPE vocab 1024, scale closest to mean {args.target} train tokens", sweep=rows, chosen=best,
           tokens_all=dict(mean=float(lens.mean()), p99=float(np.percentile(lens, 99)), max=int(lens.max())),
           tokens_val_mean=float(lens[d["val"]].mean()), recon=C.errors(phys, d["raw"]),
           recon_val=C.errors(phys[d["val"]], d["raw"][d["val"]]))
(out / "report_fast.json").write_text(json.dumps(rep, indent=1))
print(json.dumps({k: v for k, v in rep.items() if k != "sweep"}, indent=1))
