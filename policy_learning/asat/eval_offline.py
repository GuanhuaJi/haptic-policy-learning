"""Offline evaluation of trained baseline policies on the WHOLE validation split (the 6 held-out demos, 526 samples).

Model = the run's final checkpoint (ckpt_final.pt; no selection on validation), built exactly as in training
(asat/train_token_policy.py) and loaded with its state dict. Inputs = the fixed pairs (asat/build_pairs.py) through
RoboPolicy's processor; predictions denormalized with the processor. Metrics on the predicted 16-step chunks vs the
demonstrated ones, physical units: position RMSE / max (mm), yaw RMSE (deg), gripper flip rate (threshold 0.5), the
first action's position error (what a robot executes first), and the chunk's RMS jerk (m/s^3 at 10 Hz) next to the
demonstrations' own jerk. Flow-matching sampling is seeded.
    PYTHONPATH=src python asat/eval_offline.py --run runs/asat_policies/haptic_with_shade/asat/seed0 [--rep asat]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

import chunks as C  # noqa: E402
import token_codecs  # noqa: E402
from pairs_data import create_pairs_dataloader  # noqa: E402
from token_policy import SplineFMTransformerNetwork, TokenARTransformerNetwork  # noqa: E402
from policies.config import load_run_config  # noqa: E402
from policies.policies.flow_policy_transformer import FlowMatchingTransformerAttentionNetwork  # noqa: E402
from policies.algorithms.flow_matching import FlowMatchingAlgorithm  # noqa: E402
from policies.training.input_adapters import ImageInputAdapter  # noqa: E402
from policies.training.robot_processor import RobotProcessor  # noqa: E402
from policies.training.trainer import move_to_device  # noqa: E402

DT = 0.1


def build_model(rep: str, cfg, reps_dir: str, device):
    f = cfg.feature
    kw = dict(action_dim=int(np.prod(f["actions"].shape)), horizon=f["actions"].window_size,
              robot_state_dim=int(np.prod(f["state"].shape)), n_obs_steps=f["state"].window_size,
              n_image_obs_steps=f["images"].window_size, num_cameras=len(cfg.dataset.cameras),
              num_objects=len(cfg.processor.obj_to_idx), num_containers=len(cfg.processor.container_to_idx),
              input_shape=tuple(f["images"].shape), config=cfg.model)
    if rep == "fm_raw":
        return FlowMatchingTransformerAttentionNetwork(**kw).to(device)
    if rep.endswith("_fm"):
        return SplineFMTransformerNetwork(ctrl=token_codecs.SplineCtrl(rep[:-3], reps_dir), **kw).to(device)
    return TokenARTransformerNetwork(codec=token_codecs.load(rep, reps_dir), **kw).to(device)


def jerk(a):                                                     # (N, 16, 3) metres -> RMS jerk per chunk (m/s^3)
    return np.sqrt(((np.diff(a, n=3, axis=1) / DT ** 3) ** 2).sum(-1).mean(-1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--rep", default=None)
    ap.add_argument("--ckpt", default="ckpt_final.pt")
    ap.add_argument("--reps-dir", default=str(ROOT / "runs/asat_reps/haptic_with_shade"))
    ap.add_argument("--pairs", default=str(ROOT / "runs/asat_pairs/haptic_with_shade"))
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    run = Path(args.run)
    rep = args.rep or json.loads((run / "asat_train_info.json").read_text())["rep"]
    cfg = load_run_config(run / "run_config.resolved.json")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    model = build_model(rep, cfg, args.reps_dir, device)
    ck = torch.load(run / "checkpoints" / args.ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    flow = FlowMatchingAlgorithm(config=cfg.algo)
    tf = cfg.dataset.task_filter
    proc = RobotProcessor(data_dir=cfg.dataset.data_dir, config=cfg.processor, feature_config=cfg.feature,
                          include_task_slugs=list(tf.include_task_slugs) or None, exclude_task_slugs=None)
    adapter = ImageInputAdapter(feature_config=cfg.feature, cameras=tuple(cfg.dataset.cameras))
    loader = create_pairs_dataloader(pairs_root=args.pairs, seed=args.seed, batch_size=args.batch, num_workers=2,
                                     split="val", repeat=False)
    P, T, valid = [], [], []
    with torch.no_grad():
        for batch in loader:
            b = move_to_device(proc(batch), device)
            kw = adapter.pack_infer(b)
            pred = model.generate_actions(flow_algo=flow, batch_size=int(b["actions"].shape[0]), **kw)
            P.append(proc.denormalize_actions(pred.float()).cpu().numpy())
            T.append(proc.denormalize_actions(b["actions"].float()).cpu().numpy())
            valid.append(getattr(model, "last_decode_valid", 1.0))
    P, T = np.concatenate(P).astype(np.float64), np.concatenate(T).astype(np.float64)
    e = C.errors(P, T)
    first = np.linalg.norm(P[:, 0, :3] - T[:, 0, :3], axis=-1) * 1e3
    res = dict(run=str(run), rep=rep, ckpt=args.ckpt, step=ck.get("step"), n=len(P), **e,
               first_pos_rmse_mm=float(np.sqrt((first ** 2).mean())),
               jerk_pred=float(jerk(P[..., :3]).mean()), jerk_demo=float(jerk(T[..., :3]).mean()),
               decode_valid=float(np.mean(valid)))
    (run / f"eval_offline_{Path(args.ckpt).stem}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res))


if __name__ == "__main__":
    main()
