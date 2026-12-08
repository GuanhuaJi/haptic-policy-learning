"""Train a discrete AR token policy with RoboPolicy's own training entrypoint.

Runs scripts/policies/test_robot_flow_trainer_v2.py main() unchanged (config -> dataset -> processor -> optimizer /
cosine schedule -> evaluator -> RobotFlowTrainer -> checkpoints) with two names swapped in that module:
  FlowMatchingTransformerAttentionNetwork -> asat.token_policy.TokenARTransformerNetwork (same observation stack)
  ImageInputAdapter                       -> asat.token_policy.TokenInputAdapter (adds the precomputed token canvas)
    python asat/train_token_policy.py --rep asat --config asat/configs/haptic_with_shade/asat/seed0.json [--resume latest]
Env: PYTHONPATH=src; FAST_DIR (fast), OAT_DIR (oat), AC2_PY + AC2_PYTHONPATH (acodec2) -- see asat/train.sh.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import token_codecs  # noqa: E402
from token_policy import TokenARTransformerNetwork, TokenInputAdapter  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rep", required=True, choices=sorted(token_codecs.REPS))
    ap.add_argument("--reps-dir", default=str(ROOT / "runs/asat_reps/haptic_with_shade"))
    args, rest = ap.parse_known_args()
    codec = token_codecs.load(args.rep, args.reps_dir)

    spec = importlib.util.spec_from_file_location("robopolicy_trainer", ROOT / "scripts/policies/test_robot_flow_trainer_v2.py")
    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)
    base_adapter = trainer.ImageInputAdapter
    trainer.FlowMatchingTransformerAttentionNetwork = lambda **kw: TokenARTransformerNetwork(codec=codec, **kw)
    trainer.ImageInputAdapter = lambda **kw: TokenInputAdapter(base=base_adapter(**kw), table=codec.table())

    cfg_path = rest[rest.index("--config") + 1]
    cfg = json.loads(Path(cfg_path).read_text())
    assert cfg["model"]["policy_head_type"] == "transformer", "the token policy replaces the transformer head"
    out_dir = Path(cfg["logging"]["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "asat_token_policy.json").write_text(json.dumps(dict(codec.info(), config=str(cfg_path)), indent=1))
    print(f"[asat] token policy rep={args.rep} vocab={codec.vocab} seq_len={codec.seq_len} variable={codec.variable}",
          flush=True)
    sys.argv = [sys.argv[0]] + rest
    trainer.main()


if __name__ == "__main__":
    main()
