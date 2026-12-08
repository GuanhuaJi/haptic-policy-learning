"""Prepare the deployable checkpoints of the haptic_with_shade baselines as release assets (GPU / training machine).

For every rep with a finished run, writes into runs/asat_release/<group>/:
  <rep>_seed<s>_ckpt_final.pt   model weights + run_config + processor_stats (optimizer state dropped)
  <rep>_seed<s>.json            the resolved run config (CONFIG for run-policy-client.sh)
  <rep>_seed<s>_info.json       {"rep", "group"}: the representation; its files are in this branch (asat/artifacts/<group>)
  SHA256SUMS.txt
Upload them with `gh release create/upload` (see DEPLOY.md); the robot PC gets them with asat/fetch_checkpoints.sh.
    PYTHONPATH=src python asat/release_checkpoints.py [--seed 0]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
REPS = ["fm_raw", "asat_fm", "asat", "acodec2", "bin", "beast", "fast", "oat"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--group", default="haptic_with_shade")
    a = ap.parse_args()
    out = ROOT / "runs/asat_release" / a.group
    out.mkdir(parents=True, exist_ok=True)
    for rep in REPS:
        run = ROOT / "runs/asat_policies" / a.group / rep / f"seed{a.seed}"
        if not (run / "checkpoints/ckpt_final.pt").exists():
            print("skip (no final checkpoint):", rep)
            continue
        name = f"{rep}_seed{a.seed}"
        ck = torch.load(run / "checkpoints/ckpt_final.pt", map_location="cpu", weights_only=False)
        torch.save({k: ck[k] for k in ("run_config", "model_state_dict", "processor_stats", "step") if k in ck},
                   out / f"{name}_ckpt_final.pt")
        shutil.copy(run / "run_config.resolved.json", out / f"{name}.json")
        (out / f"{name}_info.json").write_text(json.dumps({"rep": rep, "group": a.group, "seed": a.seed}, indent=1))
        print(name)
    lines = []
    for p in sorted(out.iterdir()):
        if p.name != "SHA256SUMS.txt":
            lines.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}")
    (out / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n")
    print(out)


if __name__ == "__main__":
    main()
