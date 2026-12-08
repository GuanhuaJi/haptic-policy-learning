"""ActionCodec2 worker (run with the ActionCodec2 env's Python, $AC2_PY), one JSON line in -> one JSON line out.
  {"op": "decode", "streams": [[ids], ...]} (or a bare list) -> {"x": (B, 16, 7) physical chunks, "valid": (B,)}
      each stream decoded on its own with the official ActionCodec2Processor.decode; a rejected stream -> zeros,
      valid False.
  {"op": "mask", "prefixes": [[ids], ...]} -> {"allowed": [[ids], ...], "complete": [bool, ...]}
      the official grammar of this processor for the 16-step horizon (processor.grammar(16).next_token_mask /
      is_complete, as the released G0.5 constrained decoder); an illegal prefix -> no allowed ids, not complete.
    "$AC2_PY" asat/acodec2_worker.py runs/asat_reps/<group>/acodec2_tokenizer
"""
import json
import sys

import numpy as np
from actioncodec2.core.backends.actioncodec2.processor import ActionCodec2Processor

proc = ActionCodec2Processor.from_pretrained(sys.argv[1])
H = 16
grammar = proc.grammar(H)


def decode(streams):
    xs, valid = [], []
    for s in streams:
        try:
            x = np.asarray(proc.decode(s), np.float64)
            ok = x.shape == (H, 7) and np.isfinite(x).all()
        except Exception:
            x, ok = None, False
        xs.append(x.tolist() if ok else np.zeros((H, 7)).tolist())
        valid.append(bool(ok))
    return {"x": xs, "valid": valid}


def mask(prefixes):
    allowed, complete = [], []
    for p in prefixes:
        try:
            done = bool(grammar.is_complete(p))
            ids = [] if done else np.flatnonzero(np.asarray(grammar.next_token_mask(p), bool)).tolist()
        except ValueError:
            done, ids = False, []
        allowed.append(ids)
        complete.append(done)
    return {"allowed": allowed, "complete": complete}


for line in sys.stdin:
    req = json.loads(line)
    if isinstance(req, list):
        req = {"op": "decode", "streams": req}
    out = decode(req["streams"]) if req["op"] == "decode" else mask(req["prefixes"])
    sys.stdout.write(json.dumps(out) + "\n")
    sys.stdout.flush()
