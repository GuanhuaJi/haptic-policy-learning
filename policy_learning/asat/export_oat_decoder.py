"""Export the trained OAT tokenizer's decoder (token ids -> chunk in our [-1, 1] space, OAT normalizer included) as a
TorchScript module traced at batch size 1, so deployment needs only torch (no OAT code / hydra / dill).
Checks the traced module against the eager model on 300 streams. Writes <reps_dir>/oat_decoder_b1.ts.
    OAT_DIR=/path/to/oat PYTHONPATH=src python asat/export_oat_decoder.py [--reps-dir runs/asat_reps/haptic_with_shade]
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


class _Decoder(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, t):
        return self.m.detokenize(t)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps-dir", default=str(HERE.parent / "runs/asat_reps/haptic_with_shade"))
    a = ap.parse_args()
    os.environ["ASAT_OAT_EAGER"] = "1"
    import token_codecs
    c = token_codecs.load("oat", a.reps_dir)
    dec = _Decoder(c.model).eval()
    rows = torch.from_numpy(np.asarray(c._rows, np.int64))
    ts = torch.jit.trace(dec, rows[:1], check_trace=False)
    sel = np.random.default_rng(0).choice(len(rows), 300, replace=False)
    err = max(float((ts(rows[i:i + 1]) - dec(rows[i:i + 1])).abs().max()) for i in sel)
    assert err < 1e-5, err
    out = Path(a.reps_dir) / "oat_decoder_b1.ts"
    ts.save(str(out))
    print(out, "traced vs eager max |diff| on 300 streams:", err)


if __name__ == "__main__":
    main()
