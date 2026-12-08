"""Encode every frame's chunk with the trained OAT tokenizer (final checkpoint latest.ckpt, EMA weights; no selection
on validation) -> runs/asat_reps/<group>/oat.npz (ids (N, 32), vocab 1000) + report_oat.json, and export the EMA
tokenizer as oat_tokenizer.pt (plain state dict + resolved config) for the policy env (asat/token_codecs.py OatCodec).
    source $BSPLINE_REPO/third_party/scripts/env_tok.sh
    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=asat/oat "$TOK_PY" asat/build_oat.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import chunks as C  # noqa: E402


def main(group: str = C.GROUP) -> None:
    import dill
    import hydra
    import torch
    from oat.common.hydra_util import register_new_resolvers

    register_new_resolvers()
    out = C.ROOT / "runs/asat_reps" / group
    ckpt = out / "oat_run_6d/checkpoints/latest.ckpt"
    payload = torch.load(open(ckpt, "rb"), pickle_module=dill, map_location="cpu", weights_only=False)
    model = hydra.utils.instantiate(payload["cfg"].tokenizer)
    model.load_state_dict(payload["state_dicts"]["ema_model"])
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model.eval().requires_grad_(False).to(dev)
    idx = np.load(out / "index.npz")
    lo, hi, val = idx["lo"], idx["hi"], idx["val"]
    x = np.load(out / "raw.npz")["x"].astype(np.float32)
    xa = np.ascontiguousarray(C.to_active(x))                      # 6 active dims; qx = qy = 0 restored on decode
    ids, dec = [], []
    with torch.no_grad():
        for i in range(0, len(xa), 1024):
            t = model.tokenize(torch.from_numpy(xa[i:i + 1024]).to(dev))
            ids.append(t.cpu().numpy()); dec.append(model.detokenize(t).float().cpu().numpy())
    ids, dec = np.concatenate(ids).astype(np.int32), np.concatenate(dec)
    raw = C.denormalize(x.astype(np.float64), lo, hi)
    phys = C.denormalize(C.from_active(dec.astype(np.float64)), lo, hi)
    gs = int(dill.loads(payload["pickles"]["global_step"]))
    np.savez(out / "oat.npz", ids=ids, vocab=1000, active=np.array(C.ACTIVE))
    from omegaconf import OmegaConf                                 # export for the policy env (asat/token_codecs.OatCodec)
    sd = {k: v.detach().float().cpu() for k, v in payload["state_dicts"]["ema_model"].items()}
    torch.save({"state_dict": sd, "cfg": OmegaConf.to_container(payload["cfg"].tokenizer, resolve=True),
                "global_step": gs}, out / "oat_tokenizer.pt")
    rep = dict(ckpt=str(ckpt), global_step=gs, tokens=int(ids.shape[1]), vocab=1000,
               recon=C.errors(phys, raw), recon_val=C.errors(phys[val], raw[val]))
    (out / "report_oat.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
