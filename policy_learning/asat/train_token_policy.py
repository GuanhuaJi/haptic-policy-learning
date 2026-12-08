"""Train a baseline policy with RoboPolicy's own training entrypoint.

Runs scripts/policies/test_robot_flow_trainer_v2.py main() unchanged (config -> processor -> model -> optimizer /
cosine schedule -> evaluator -> RobotFlowTrainer -> checkpoints), with names swapped in that module:
  create_robot_dataloader -> asat.pairs_data.create_pairs_dataloader (pre-dumped pairs, asat/build_pairs.py;
                             byte-identical samples, no online video decoding; --online keeps RoboPolicy's loader)
  and for the token reps only:
  FlowMatchingTransformerAttentionNetwork -> asat.token_policy.TokenARTransformerNetwork (same observation stack)
  ImageInputAdapter                       -> asat.token_policy.TokenInputAdapter (adds the precomputed token canvas)
--rep fm_raw trains the original flow-matching policy (no model swap).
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
from pairs_data import create_pairs_dataloader  # noqa: E402
from token_policy import SplineFMTransformerNetwork, TokenARTransformerNetwork, TokenInputAdapter  # noqa: E402

FM_REPS = ["fm_raw", "asat_fm", "beast_fm"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rep", required=True, choices=FM_REPS + sorted(token_codecs.REPS))
    ap.add_argument("--reps-dir", default=str(ROOT / "runs/asat_reps/haptic_with_shade"))
    ap.add_argument("--pairs", default=str(ROOT / "runs/asat_pairs/haptic_with_shade"))
    ap.add_argument("--online", action="store_true", help="use RoboPolicy's online video-decoding loader")
    args, rest = ap.parse_known_args()

    spec = importlib.util.spec_from_file_location("robopolicy_trainer", ROOT / "scripts/policies/test_robot_flow_trainer_v2.py")
    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)

    cfg_path = rest[rest.index("--config") + 1]
    cfg = json.loads(Path(cfg_path).read_text())
    out_dir = Path(cfg["logging"]["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    info = dict(rep=args.rep, config=str(cfg_path), loader="online" if args.online else f"pairs:{args.pairs}")
    if not args.online:
        seed = int(cfg["seed"])
        trainer.create_robot_dataloader = lambda **kw: create_pairs_dataloader(pairs_root=args.pairs, seed=seed, **kw)
    base_adapter = trainer.ImageInputAdapter
    if args.rep in ("asat_fm", "beast_fm"):
        ctrl = token_codecs.SplineCtrl(args.rep[:-3], args.reps_dir)
        trainer.FlowMatchingTransformerAttentionNetwork = lambda **kw: SplineFMTransformerNetwork(ctrl=ctrl, **kw)
        trainer.ImageInputAdapter = lambda **kw: TokenInputAdapter(base=base_adapter(**kw), table=ctrl.table(),
                                                                   out_key="ctrl")
        info.update(ctrl.info())
    elif args.rep != "fm_raw":
        assert cfg["model"]["policy_head_type"] == "transformer", "the token policy replaces the transformer head"
        codec = token_codecs.load(args.rep, args.reps_dir)
        trainer.FlowMatchingTransformerAttentionNetwork = lambda **kw: TokenARTransformerNetwork(codec=codec, **kw)
        trainer.ImageInputAdapter = lambda **kw: TokenInputAdapter(base=base_adapter(**kw), table=codec.table())
        info.update(codec.info())
    (out_dir / "asat_train_info.json").write_text(json.dumps(info, indent=1))
    print(f"[asat] {json.dumps(info)}", flush=True)
    sys.argv = [sys.argv[0]] + rest
    trainer.main()


if __name__ == "__main__":
    main()
