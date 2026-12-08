"""Make a self-contained deployment bundle of one trained baseline, to run the policy server ON the robot PC.

runs/asat_deploy/<rep>_seed<s>/
  <rep>_seed<s>_ckpt_final.pt   model weights + run_config + processor_stats (optimizer state dropped)
  <rep>_seed<s>.json            the resolved run config (CONFIG for run-policy-client.sh)
  asat_train_info.json          the representation (read by asat/policy_runtime.py)
  reps/                         the representation files it needs (set ASAT_REPS_DIR to this folder)
The robot PC also needs this repository's ASAT branch (policy_learning/asat) in its ROBO_ROOT. fm_raw / asat_fm /
bin / beast / asat run in RoboPolicy's own env; fast needs FAST_DIR (the official FAST processor folder), oat needs
OAT_DIR + einops / zarr / dill / hydra-core, acodec2 needs the ActionCodec2 env (AC2_PY) -- serve those from the GPU
machine instead (asat/serve.sh).
    PYTHONPATH=src python asat/make_deploy_bundle.py <rep> [--seed 0]
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
NEEDS = {"fm_raw": [], "asat_fm": ["asat.npz"], "beast_fm": ["beast.npz"], "bin": ["bin.npz"], "beast": ["beast.npz"],
         "asat": ["asat.npz"], "fast": ["fast.npz", "fast_tokenizer"], "oat": ["oat.npz", "oat_tokenizer.pt"],
         "acodec2": ["acodec2.npz", "acodec2_tokenizer", "report_acodec2.json"]}
COMMON = ["index.npz", "raw.npz"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("rep", choices=sorted(NEEDS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--group", default="haptic_with_shade")
    a = ap.parse_args()
    run = ROOT / "runs/asat_policies" / a.group / a.rep / f"seed{a.seed}"
    name = f"{a.rep}_seed{a.seed}"
    out = ROOT / "runs/asat_deploy" / name
    out.mkdir(parents=True, exist_ok=True)
    ck = torch.load(run / "checkpoints/ckpt_final.pt", map_location="cpu", weights_only=False)
    torch.save({k: ck[k] for k in ("run_config", "model_state_dict", "processor_stats", "step") if k in ck},
               out / f"{name}_ckpt_final.pt")
    shutil.copy(run / "run_config.resolved.json", out / f"{name}.json")
    info = json.loads((run / "asat_train_info.json").read_text()) if (run / "asat_train_info.json").exists() \
        else {"rep": "fm_raw"}
    if NEEDS[a.rep]:
        reps = Path(info["reps_dir"])
        info["reps_dir"] = "reps"
        for f in COMMON + NEEDS[a.rep]:
            src, dst = reps / f, out / "reps" / f
            dst.parent.mkdir(parents=True, exist_ok=True)
            (shutil.copytree(src, dst, dirs_exist_ok=True) if src.is_dir() else shutil.copy(src, dst))
    (out / "asat_train_info.json").write_text(json.dumps(info, indent=1))
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / 2 ** 20
    print(f"{out}  ({size:.0f} MB)")


if __name__ == "__main__":
    main()
