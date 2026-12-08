"""ActionCodec2 decode worker (run with the ActionCodec2 env's Python, $AC2_PY). One JSON line in = list of token
streams; one JSON line out = {"x": (B, 16, 7) decoded physical chunks, "valid": (B,)}. Each stream is decoded on its
own with the official ActionCodec2Processor.decode; a stream the official decode rejects gives zeros, valid False.
    "$AC2_PY" asat/acodec2_worker.py runs/asat_reps/<group>/acodec2_tokenizer
"""
import json
import sys

import numpy as np
from actioncodec2.core.backends.actioncodec2.processor import ActionCodec2Processor

proc = ActionCodec2Processor.from_pretrained(sys.argv[1])
H = 16
for line in sys.stdin:
    streams = json.loads(line)
    xs, valid = [], []
    for s in streams:
        try:
            x = np.asarray(proc.decode(s), np.float64)
            ok = x.shape == (H, 7) and np.isfinite(x).all()
        except Exception:
            x, ok = None, False
        xs.append(x.tolist() if ok else np.zeros((H, 7)).tolist())
        valid.append(bool(ok))
    sys.stdout.write(json.dumps({"x": xs, "valid": valid}) + "\n")
    sys.stdout.flush()
