"""Deployment runtime for every baseline policy (RAW FM, ASAT / BEAST FM on control points, token AR policies).

AsatPolicyRuntime = RoboPolicy's FanucPolicyRuntime (image crops, history stacking, force windows, processor,
timing) with two changes:
  * load_asat_policy builds the model of the checkpoint's representation (asat_train_info.json of its run / $ASAT_REP;
    otherwise RoboPolicy's own flow model) -- same processor (checkpoint 'processor_stats') as
    policies.training.policy_loading.load_robot_flow_policy;
  * action_dim is always advertised as 8 (decoded chunk), and a token stream that does not decode is NEVER sent as
    a motion: the chunk is replaced by "hold the current pose" (gripper 0.5 = keep its state) and flagged.
The representation files (runs/asat_reps/<group>: spline matrices, fitted tokenizers) are read from the path stored
in asat_train_info.json, or from $ASAT_REPS_DIR when the deployment machine keeps them elsewhere.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "scripts/policies"))

import token_codecs  # noqa: E402
from token_policy import SplineFMTransformerNetwork, TokenARTransformerNetwork  # noqa: E402
from fanuc_policy_runtime import FanucPolicyRuntime  # noqa: E402
import fanuc_policy_runtime  # noqa: E402
from policies.algorithms.flow_matching import FlowMatchingAlgorithm  # noqa: E402
from policies.policies.flow_policy_transformer import FlowMatchingTransformerAttentionNetwork  # noqa: E402
from policies.training.policy_loading import _checkpoint_run_config  # noqa: E402
from policies.training.policy_wrapper import RobotFlowPolicyWrapper  # noqa: E402
from policies.training.robot_processor import RobotProcessor  # noqa: E402


def _reps_dir(info: dict) -> str:
    """$ASAT_REPS_DIR, else the run's reps dir if it exists here, else the copy committed in this branch."""
    if os.environ.get("ASAT_REPS_DIR"):
        return os.environ["ASAT_REPS_DIR"]
    if info.get("reps_dir") and Path(info["reps_dir"]).is_dir():
        return info["reps_dir"]
    return str(HERE / "artifacts" / info.get("group", "haptic_with_shade"))


def train_info(ckpt: Path) -> dict:
    """Representation of a checkpoint: $ASAT_REP, else asat_train_info.json of its run (written by
    asat/train_token_policy.py; RoboPolicy checkpoints do not store it), else the original flow model."""
    if os.environ.get("ASAT_REP"):
        return {"rep": os.environ["ASAT_REP"], "reps_dir": os.environ.get("ASAT_REPS_DIR", "")}
    side = ckpt.parent / ckpt.name.replace("_ckpt_final.pt", "_info.json")      # released checkpoints
    if side != ckpt and side.exists():
        return json.loads(side.read_text())
    for d in (ckpt.parent, ckpt.parent.parent):
        p = d / "asat_train_info.json"
        if p.exists():
            info = json.loads(p.read_text())
            if info.get("reps_dir") and not Path(info["reps_dir"]).is_absolute():   # deployment bundle: "reps"
                info["reps_dir"] = str(d / info["reps_dir"])
            return info
    return {"rep": "fm_raw"}


def load_asat_policy(path: str | Path, *, device: str | torch.device = "cpu") -> RobotFlowPolicyWrapper:
    ck = torch.load(Path(path), map_location=device, weights_only=False)
    cfg = _checkpoint_run_config(ck)
    f = cfg.feature
    kw = dict(action_dim=int(np.prod(f["actions"].shape)), horizon=f["actions"].window_size,
              robot_state_dim=int(np.prod(f["state"].shape)), n_obs_steps=f["state"].window_size,
              n_image_obs_steps=f["images"].window_size, num_cameras=len(cfg.dataset.cameras),
              num_objects=len(cfg.processor.obj_to_idx), num_containers=len(cfg.processor.container_to_idx),
              input_shape=(3, int(cfg.model.raw_image_size), int(cfg.model.raw_image_size)), config=cfg.model)
    info = train_info(Path(path))
    rep = info["rep"]
    if rep in token_codecs.REPS:
        model = TokenARTransformerNetwork(codec=token_codecs.load(rep, _reps_dir(info)), **kw)
    elif rep in ("asat_fm", "beast_fm"):
        model = SplineFMTransformerNetwork(ctrl=token_codecs.SplineCtrl(rep[:-3], _reps_dir(info)), **kw)
    elif rep == "fm_raw":
        model = FlowMatchingTransformerAttentionNetwork(**kw)
    else:
        raise ValueError(f"unknown representation {rep!r}")
    model.load_state_dict(ck["model_state_dict"])
    model.to(device)
    model.set_flow_algo(FlowMatchingAlgorithm(config=cfg.algo))
    processor = RobotProcessor(config=cfg.processor, feature_config=f, preloaded_stats=ck.get("processor_stats", {}))
    return RobotFlowPolicyWrapper(model=model, processor=processor, cameras=list(cfg.dataset.cameras), feature_config=f)


class AsatPolicyRuntime(FanucPolicyRuntime):
    def __init__(self, **kwargs) -> None:
        fanuc_policy_runtime.load_robot_flow_policy = load_asat_policy
        super().__init__(**kwargs)
        self.action_dim = 8
        m = self.policy.model
        self.rep = (getattr(m, "codec", None) and m.codec.name) or (getattr(m, "ctrl", None) and f"{m.ctrl.name}_fm") \
            or "fm_raw"
        print(f"[asat-runtime] rep={self.rep} model={type(m).__name__} action_dim=8", flush=True)

    @torch.no_grad()
    def predict(self, *, state, **kwargs) -> dict[str, Any]:
        result = super().predict(state=state, **kwargs)
        valid = float(getattr(self.policy.model, "last_decode_valid", 1.0))
        result["rep"] = self.rep
        result["decode_valid"] = valid
        if valid < 1.0:
            s = np.asarray(state, dtype=np.float32)
            s = s[-1] if s.ndim == 2 else s
            hold = np.concatenate([s[:3], s[3:7], [0.5]]).astype(np.float32)          # pose + "keep gripper"
            result["actions"] = np.repeat(hold[None], result["actions"].shape[0], 0)
            print("[asat-runtime] WARNING: token stream did not decode; sending a hold-pose chunk", flush=True)
        return result
