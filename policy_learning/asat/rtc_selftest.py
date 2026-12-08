"""Offline checks of the KV cache and the RTC hand-offs on validation samples (fixed pairs, asat/build_pairs.py).

KV cache: greedy tokens with and without the cache must be identical; reports the speed-up.
RTC: for pairs of observations s steps apart in one validation demo, chunk A is generated at the first, chunk B at the
second either naively or as an RTC continuation of A (start = s, delay = D, exactly what the server builds from a
client request, AsatPolicyRuntime.rtc_condition). Reported (physical position, mm): the switch jump |B[D] - A[s+D]|
(the client switches to B after D executed steps), the committed-part mismatch |B[:D] - A[s:s+D]|, and B's error vs
the demonstrated chunk (RTC must not hurt accuracy).
    PYTHONPATH=src python asat/rtc_selftest.py [--reps asat bin beast asat_fm fm_raw fast] [--starts 2 3 4] [--delay 2]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from pairs_data import PairsDataset  # noqa: E402
from policy_runtime import AsatPolicyRuntime, load_asat_policy  # noqa: E402
from policies.training.input_adapters import ImageInputAdapter  # noqa: E402
from policies.training.trainer import move_to_device  # noqa: E402
from torch.utils.data.dataloader import default_collate  # noqa: E402


def ckpt_of(rep: str) -> Path:
    rel = HERE / f"checkpoints/haptic_with_shade/{rep}_seed0_ckpt_final.pt"
    return rel if rel.exists() else ROOT / f"runs/asat_policies/haptic_with_shade/{rep}/seed0/checkpoints/ckpt_final.pt"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", nargs="+", default=["asat", "bin", "beast", "asat_fm", "fm_raw", "fast"])
    ap.add_argument("--starts", nargs="+", type=int, default=[2, 3, 4])
    ap.add_argument("--delay", type=int, default=2)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--pairs", default=str(ROOT / "runs/asat_pairs/haptic_with_shade/val"))
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = PairsDataset(args.pairs)
    pos = {(k, f): i for i, (k, f) in enumerate(zip(ds.meta["demo_key"], ds.meta["frame_idx"]))}
    rng = np.random.default_rng(0)
    out = {}
    for rep in args.reps:
        pol = load_asat_policy(ckpt_of(rep), device=dev)
        model, proc = pol.model.eval(), pol.processor
        adapter = ImageInputAdapter(feature_config=pol.feature_config, cameras=tuple(pol.cameras))
        rt = SimpleNamespace(rep=rep, H=16, history=OrderedDict())

        def gen(i, cond=None, seed=0):
            b = proc(move_to_device(default_collate([ds[i]]), dev))
            model.rtc_cond = cond
            torch.manual_seed(seed)                                   # flow models: A and B use different noise
            x = model.generate_actions(flow_algo=model.flow_algo, batch_size=1, **adapter.pack_infer(b))
            model.rtc_cond = None
            return (proc.denormalize_actions(x.float()).cpu().numpy()[0],
                    proc.denormalize_actions(b["actions"].float()).cpu().numpy()[0], model.rtc_last)

        res = {}
        if hasattr(model, "use_cache"):                               # KV cache: identical tokens, speed-up
            same, t_c, t_n = 0, 0.0, 0.0
            for i in rng.choice(len(ds), 10, replace=False):
                model.use_cache = True; t0 = time.time(); gen(int(i)); t_c += time.time() - t0
                a = model.rtc_last["tokens"]
                model.use_cache = False; t0 = time.time(); gen(int(i)); t_n += time.time() - t0
                same += a == model.rtc_last["tokens"]
                model.use_cache = True
            res["kv_cache"] = dict(identical=f"{same}/10", ms_cached=round(t_c * 100, 1), ms_uncached=round(t_n * 100, 1))
        for s in args.starts:
            cand = [i for i, (k, f) in enumerate(zip(ds.meta["demo_key"], ds.meta["frame_idx"])) if (k, f + s) in pos]
            rows = {"naive": [], "rtc": []}
            for i in rng.choice(cand, min(args.n, len(cand)), replace=False):
                j = pos[(ds.meta["demo_key"][i], ds.meta["frame_idx"][i] + s)]
                A, _, last = gen(int(i), seed=1)
                rt.history = OrderedDict({0: last})
                cond, info = AsatPolicyRuntime.rtc_condition(rt, {"chunk_id": 0, "start": s, "delay": args.delay})
                D = args.delay
                for mode, c in (("naive", None), ("rtc", cond)):
                    B, gt, _ = gen(j, c, seed=2)
                    rows[mode].append([np.linalg.norm(B[D, :3] - A[s + D, :3]) * 1e3,
                                       np.sqrt((np.linalg.norm(B[:D, :3] - A[s:s + D, :3], axis=-1) ** 2).mean()) * 1e3,
                                       np.sqrt((np.linalg.norm(B[:, :3] - gt[:, :3], axis=-1) ** 2).mean()) * 1e3])
            res[f"start{s}"] = {m: dict(zip(["jump_mm", "committed_mm", "vs_demo_mm"], np.mean(v, 0).round(3).tolist()))
                                for m, v in rows.items()} | {"rtc_info": info}
        out[rep] = res
        print(rep, json.dumps(res), flush=True)
        del pol, model
        torch.cuda.empty_cache()
    (ROOT / "runs/asat_policies/haptic_with_shade/rtc_selftest.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
