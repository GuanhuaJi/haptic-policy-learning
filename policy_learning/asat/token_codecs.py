"""Token codecs of the action representations in runs/asat_reps/<group>/ (built by asat/build_*.py).

Every codec exposes
    vocab        number of action tokens (ids 0 .. vocab-1); EOS = vocab, PAD = vocab + 1, BOS = vocab + 2
    seq_len      canvas length L (fixed reps: their token count; variable reps: max stream length + 1 for EOS)
    variable     True if streams have variable length (FAST, ActionCodec2): canvas = ids + [EOS] + [PAD] * ...
    table()      TokenTable: (demo_key, frame_idx) -> precomputed canvas row (training targets)
    decode(rows) list of token lists (no EOS / PAD) -> (x01 (B, 16, 8) float32, valid (B,) bool)
x01 is RoboPolicy's minmax action space ((x - min) / (max - min + 1e-6), RobotProcessor), i.e. what the flow policy
predicts, so generate_actions of the token policy is a drop-in replacement. Reps encode the 6 active dims; decode
pads qx = qy = 0 (normalized -1 -> x01 0). An invalid stream decodes to x01 = 0.5 (valid = False).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import chunks as C  # noqa: E402

H, A = C.H, len(C.ACTIVE)
NB = 1024


def _x01(xn_active: np.ndarray) -> np.ndarray:
    return ((C.from_active(np.asarray(xn_active, np.float64)) + 1.0) * 0.5).astype(np.float32)


class TokenTable:
    """Precomputed canvases for every training-loader sample, keyed by (demo_key, frame_idx)."""

    def __init__(self, reps_dir: Path, rows: np.ndarray):
        idx = np.load(reps_dir / "index.npz")
        keys = [str(k) for k in idx["keys"]]
        self.rows = torch.from_numpy(rows.astype(np.int64))
        self.chunks = torch.from_numpy(((np.load(reps_dir / "raw.npz")["x"] + 1.0) * 0.5).astype(np.float32))
        self.pos = {(keys[d], int(s)): i for i, (d, s) in enumerate(zip(idx["demo"], idx["start"]))}

    def _sel(self, demo_keys, frame_idx) -> list[int]:
        fi = frame_idx.tolist() if torch.is_tensor(frame_idx) else list(frame_idx)
        try:
            return [self.pos[(str(k), int(f))] for k, f in zip(demo_keys, fi)]
        except KeyError as e:
            raise KeyError(f"sample {e} has no precomputed tokens; rebuild runs/asat_reps") from None

    def lookup(self, demo_keys, frame_idx) -> torch.Tensor:
        return self.rows[self._sel(demo_keys, frame_idx)]

    def lookup_chunk(self, demo_keys, frame_idx) -> torch.Tensor:
        """The sample's 16 x 8 chunk in RoboPolicy's minmax space (to check alignment with the loader batch)."""
        return self.chunks[self._sel(demo_keys, frame_idx)]


class Codec:
    variable = False

    def __init__(self, name: str, reps_dir: Path):
        self.name, self.reps_dir = name, Path(reps_dir)
        self.z = np.load(self.reps_dir / f"{name}.npz")
        self.vocab = int(self.z["vocab"])
        self.EOS, self.PAD, self.BOS = self.vocab, self.vocab + 1, self.vocab + 2
        ids = self.z["ids"]
        if self.variable:
            lens = self.z["lengths"]
            self.seq_len = int(lens.max()) + 1
            rows = np.full((len(ids), self.seq_len), self.PAD, np.int64)
            for i, n in enumerate(lens):
                rows[i, :n] = ids[i, :n]
                rows[i, n] = self.EOS
        else:
            self.seq_len = int(ids.shape[1])
            rows = ids.astype(np.int64)
        self._rows = rows

    def table(self) -> TokenTable:
        return TokenTable(self.reps_dir, self._rows)

    def info(self) -> dict:
        return dict(rep=self.name, reps_dir=str(self.reps_dir), vocab=self.vocab, seq_len=self.seq_len,
                    variable=self.variable)


class BinCodec(Codec):
    def decode(self, rows):
        ids = np.clip(np.asarray(rows, np.int64), 0, NB - 1).reshape(len(rows), H, A)
        return _x01(ids / (NB - 1) * 2.0 - 1.0), np.ones(len(rows), bool)


class SplineCodec(Codec):
    """BEAST / ASAT: 11 control points x 6 dims, 1024 bins each; chunk = B (16 x 11) @ control points."""

    def decode(self, rows):
        ids = np.clip(np.asarray(rows, np.int64), 0, NB - 1).reshape(len(rows), -1, A)
        c = ids / (NB - 1) * 2.0 - 1.0
        return _x01(np.einsum("hk,nka->nha", self.z["B"], c)), np.ones(len(rows), bool)


def _byte_decoder() -> dict:
    """GPT-2 / tokenizers ByteLevel: printable unicode char -> byte."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


class FastCodec(Codec):
    """Official FAST processor (vendored in asat/vendor/fast; $FAST_DIR overrides). Lenient decode as in our ArmTrack wrapper:
    a stream whose BPE decode does not give exactly 16 x 6 DCT symbols is truncated / zero-filled and flagged."""
    variable = True

    def __init__(self, name, reps_dir, fast_dir: str | None = None):
        super().__init__(name, reps_dir)
        fast_dir = fast_dir or os.environ.get("FAST_DIR") or str(HERE / "vendor/fast")    # official processor, vendored
        sys.path.insert(0, fast_dir)
        from processing_action_tokenizer import UniversalActionProcessor
        self.proc = UniversalActionProcessor.from_pretrained(str(self.reps_dir / "fast_tokenizer"))
        assert abs(float(self.proc.scale) - float(self.z["scale"])) < 1e-9
        self._build_grammar()

    def _build_grammar(self):
        """FAST grammar (port of BSplineEncoder EXP/ArmTrack armtrack/grammar.py FASTGrammar): the byte-level BPE bytes
        must form UTF-8 characters whose code points lie in the fitted symbol alphabet [0, max_token - min_token],
        exactly 16 x 6 of them, then EOS; a token is legal only if the stream can still be completed within the canvas.
        max_token is recomputed from the fit data with the official fit's formula (it is not saved)."""
        from scipy.fft import dct
        idx = np.load(self.reps_dir / "index.npz")
        xa = np.load(self.reps_dir / "raw.npz")["x"][~idx["val"]][..., idx["active"]].astype(np.float64)
        q = np.around(np.concatenate([dct(a, axis=0, norm="ortho").flatten() for a in xa]) * self.proc.scale)
        assert int(q.min()) == int(self.proc.min_token), (q.min(), self.proc.min_token)
        amax = int(q.max()) - int(self.proc.min_token)
        assert 127 < amax < 2048, amax
        lead_max, cont_lim = 0xC0 | (amax >> 6), 0x80 | (amax & 63)
        dec = _byte_decoder()
        V, self.N, self.L = self.vocab, H * A, self.seq_len
        ok = np.zeros((3, V), bool); end = np.zeros((3, V), np.int64); add = np.zeros((3, V), np.int64)
        for t in range(V):
            chars = self.proc.bpe_tokenizer.convert_ids_to_tokens(t)
            if not chars or any(c not in dec for c in chars):
                continue
            bts = [dec[c] for c in chars]
            for p0 in range(3):
                p, n, good = p0, 0, True
                for b in bts:
                    if p == 0:
                        if b < 0x80:
                            n += 1
                        elif 0xC2 <= b < lead_max:
                            p = 1
                        elif b == lead_max:
                            p = 2
                        else:
                            good = False; break
                    elif 0x80 <= b <= (0xBF if p == 1 else cont_lim):
                        n += 1; p = 0
                    else:
                        good = False; break
                ok[p0, t], end[p0, t], add[p0, t] = good, p, n
        feas = np.zeros((3, self.L + 1, self.N + 1), bool)
        feas[0, 0, 0] = True
        for r in range(1, self.L + 1):
            feas[:, r] = feas[:, r - 1]
            for p0 in range(3):
                for t in np.nonzero(ok[p0])[0]:
                    a, e = add[p0, t], end[p0, t]
                    if a <= self.N:
                        feas[p0, r, a:] |= feas[e, r - 1, :self.N + 1 - a]
        self._ok, self._end, self._add, self._feas = ok, end, add, feas

    def allowed(self, prefixes) -> np.ndarray:
        m = np.zeros((len(prefixes), self.vocab + 1), bool)
        for i, pre in enumerate(prefixes):
            if any(t >= self.vocab for t in pre):                  # row already ended (EOS / PAD)
                continue
            p = n = 0
            for t in pre:
                n, p = n + self._add[p, t], self._end[p, t]
            r = int(np.clip(self.L - 2 - len(pre), 0, self.L))
            n2 = n + self._add[p]
            can = self._feas[self._end[p], r, np.clip(self.N - n2, 0, self.N)]
            m[i, :self.vocab] = self._ok[p] & (n2 <= self.N) & can
            m[i, self.EOS] = (n == self.N) and (p == 0)
        return m

    def decode(self, rows):
        from scipy.fft import idct
        out, valid = np.zeros((len(rows), H, A)), np.ones(len(rows), bool)
        for i, r in enumerate(rows):
            r = [int(t) for t in r if 0 <= int(t) < self.vocab]
            ok = len(r) == len(rows[i])
            try:
                s = self.proc.bpe_tokenizer.decode(r)
                coef = np.array([ord(ch) + self.proc.min_token for ch in s], np.float64)
            except Exception:
                coef, ok = np.zeros(0), False
            if len(coef) != H * A:
                ok = False
                coef = np.concatenate([coef, np.zeros(max(0, H * A - len(coef)))])[:H * A]
            out[i] = idct(coef.reshape(H, A) / self.proc.scale, axis=0, norm="ortho")
            valid[i] = ok
        x = _x01(out)
        x[~valid] = 0.5
        return x, valid


class ACodec2Codec(Codec):
    """Official ActionCodec2 decode + grammar. The package needs Python >= 3.12, so it runs in a persistent worker
    (asat/acodec2_worker.py) in asat/.venv-ac2 (built from the vendored source by asat/setup_deploy.sh; $AC2_PY
    overrides); streams go over stdin / stdout as JSON lines."""
    variable = True

    def __init__(self, name, reps_dir, ac2_py: str | None = None):
        super().__init__(name, reps_dir)
        local = HERE / ".venv-ac2/bin/python"                       # asat/setup_deploy.sh (vendor/actioncodec2)
        ac2_py = ac2_py or os.environ.get("AC2_PY") or (str(local) if local.exists() else None)
        if not ac2_py:
            raise ValueError("ActionCodec2 needs its Python 3.12 env: run asat/setup_deploy.sh (or set AC2_PY)")
        rep = json.loads((self.reps_dir / "report_acodec2.json").read_text())
        self.mid, self.yaw_mid = np.array(rep["mid"]), float(rep["yaw_mid"])
        idx = np.load(self.reps_dir / "index.npz")
        self.lo, self.hi = idx["lo"].astype(np.float64), idx["hi"].astype(np.float64)
        env = dict(os.environ, PYTHONPATH=os.environ.get("AC2_PYTHONPATH", ""))
        self.proc = subprocess.Popen([ac2_py, str(HERE / "acodec2_worker.py"), str(self.reps_dir / "acodec2_tokenizer")],
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1, env=env)

    def _ask(self, req: dict) -> dict:
        self.proc.stdin.write(json.dumps(req) + "\n")
        return json.loads(self.proc.stdout.readline())

    def allowed(self, prefixes) -> np.ndarray:
        """(B, vocab + 1) legal next outputs (action ids, EOS) under the official ActionCodec2 grammar: while the
        stream is incomplete its next_token_mask, once complete only EOS (as the released constrained decoder)."""
        res = self._ask({"op": "mask", "prefixes": [[int(t) for t in p] for p in prefixes]})
        m = np.zeros((len(prefixes), self.vocab + 1), bool)
        for i, (ids, done) in enumerate(zip(res["allowed"], res["complete"])):
            m[i, ids] = True
            m[i, self.EOS] = bool(done)
        return m

    def decode(self, rows):
        res = self._ask({"op": "decode", "streams": [[int(t) for t in r] for r in rows]})
        b = np.array(res["x"], np.float64)                         # (B, 16, 7): pos - mid | rotvec | gripper
        valid = np.array(res["valid"], bool)
        y = b[..., 5] + self.yaw_mid
        z = np.zeros_like(y)
        a8 = np.concatenate([b[..., :3] + self.mid[:3], np.stack([z, z, np.sin(y / 2), np.cos(y / 2)], -1),
                             b[..., 6:7]], -1)
        x = ((a8 - self.lo) / (self.hi - self.lo + 1e-6)).astype(np.float32)
        x[..., C.CONST] = 0.0
        x[~valid] = 0.5
        return x, valid


class OatCodec(Codec):
    """OAT tokenizer exported by asat/build_oat.py (oat_tokenizer.pt: EMA state dict + resolved config); modules from
    BSplineEncoder third_party/ref_code/oat (needs einops). detokenize returns our [-1, 1] space (OAT normalizer)."""

    def __init__(self, name, reps_dir, oat_dir: str | None = None, device: str = "cpu"):
        super().__init__(name, reps_dir)
        self.device, self.traced = device, None
        ts = self.reps_dir / "oat_decoder_b1.ts"                 # asat/export_oat_decoder.py: needs only torch
        if ts.exists() and not os.environ.get("ASAT_OAT_EAGER"):
            self.traced = torch.jit.load(str(ts), map_location=device)
            return
        oat_dir = oat_dir or os.environ.get("OAT_DIR")
        if not oat_dir:
            raise ValueError("OAT codec needs oat_decoder_b1.ts in the reps dir, or OAT_DIR (the OAT code)")
        sys.path.insert(0, oat_dir)
        blob = torch.load(self.reps_dir / "oat_tokenizer.pt", map_location="cpu", weights_only=True)
        self.model = _instantiate(blob["cfg"])
        self.model.load_state_dict(blob["state_dict"])
        self.model.eval().requires_grad_(False).to(device)

    def decode(self, rows):
        t = torch.as_tensor(np.clip(np.asarray(rows, np.int64), 0, self.vocab - 1), device=self.device)
        with torch.no_grad():
            if self.traced is not None:                              # traced at batch 1: one row at a time
                xn = torch.cat([self.traced(t[i:i + 1]) for i in range(len(t))]).float().cpu().numpy()
            else:
                xn = self.model.detokenize(t).float().cpu().numpy()
        return _x01(xn), np.ones(len(rows), bool)


def _instantiate(cfg):
    """Minimal hydra-style `_target_` instantiation (no hydra needed in the policy env)."""
    import importlib
    if isinstance(cfg, dict):
        kw = {k: _instantiate(v) for k, v in cfg.items() if k != "_target_"}
        if "_target_" in cfg:
            mod, cls = cfg["_target_"].rsplit(".", 1)
            return getattr(importlib.import_module(mod), cls)(**kw)
        return kw
    if isinstance(cfg, list):
        return [_instantiate(v) for v in cfg]
    return cfg


class SplineCtrl:
    """Continuous ASAT / BEAST control points for flow matching: target = control points in RoboPolicy's minmax scale
    (ctrl01 = (ctrl + 1) / 2, 11 x 6 active dims). The basis rows sum to 1, so B @ ctrl01 = x01 exactly (the affine
    map commutes); decode pads qx = qy = 0."""

    def __init__(self, name: str, reps_dir: str | Path):
        self.name, self.reps_dir = name, Path(reps_dir)
        z = np.load(self.reps_dir / f"{name}.npz")
        self.B = torch.from_numpy(z["B"].astype(np.float32))                              # (16, 11)
        assert np.allclose(z["B"].sum(1), 1.0)
        self._rows = (z["ctrl"].astype(np.float32) + 1.0) * 0.5                            # (N, 11, 6)
        self.n_ctrl, self.dim = int(self._rows.shape[1]), int(self._rows.shape[2])

    def table(self) -> TokenTable:
        t = TokenTable(self.reps_dir, np.zeros((len(self._rows), 1)))
        t.rows = torch.from_numpy(self._rows)
        return t

    def decode(self, ctrl01: torch.Tensor) -> torch.Tensor:
        """(B, 11, 6) -> (B, 16, 8) in RoboPolicy's minmax action space."""
        x = torch.einsum("hk,bka->bha", self.B.to(ctrl01.device, ctrl01.dtype), ctrl01)
        out = x.new_zeros(x.shape[0], x.shape[1], 8)
        out[..., C.ACTIVE] = x
        return out

    def info(self) -> dict:
        return dict(rep=f"{self.name}_fm", reps_dir=str(self.reps_dir), n_ctrl=self.n_ctrl, dim=self.dim)


REPS = {"bin": BinCodec, "beast": SplineCodec, "asat": SplineCodec, "fast": FastCodec, "acodec2": ACodec2Codec,
        "oat": OatCodec}


def load(rep: str, reps_dir: str | Path) -> Codec:
    return REPS[rep](rep, Path(reps_dir))
