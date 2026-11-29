#!/usr/bin/env python3
"""Generate the four controlled HexkeySingleTurnV2 state-auxiliary runs."""

from __future__ import annotations

import copy
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DEPLOY_ROOT = Path("/mnt/data/home/ubuntu/work/robopolicy")
BASE_CONFIG = (
    ROOT
    / "experiment/hexkey_mix/state20_configs/"
    "hexkey_mix_A_10hz_chunk16_state20_lstm_p10k_seed0.json"
)
OUT_DIR = ROOT / "experiment/hexkey_single/v2_state_aux_20260808_configs"
RUN_ROOT = DEPLOY_ROOT / "experiment/hexkey_single/artifacts/runs_hexkey_single_v2_state_aux_20260808"
DATASET_ROOT = DEPLOY_ROOT / "datasets/fanuc85_hexkey_single_v2_10hz_fw64"
TASK_SLUG = "fanuc85_hexkey_single_v2_10hz_fw64"


RUNS = (
    {
        "name": "hexkey_single_v2_A_10hz_chunk16_state20_lstm_h24_baseline_seed0",
        "hidden": 24,
        "relative": False,
        "trajectory_weight": 0.0,
        "alias_weight": 0.0,
        "dropout": (0.0, 0.0, 0.0, 0.0),
    },
    {
        "name": "hexkey_single_v2_B_10hz_chunk16_state20_lstm_h24_relative_traj_seed0",
        "hidden": 24,
        "relative": True,
        "trajectory_weight": 0.1,
        "alias_weight": 0.0,
        "dropout": (0.0, 0.0, 0.0, 0.0),
    },
    {
        "name": "hexkey_single_v2_C_10hz_chunk16_state20_lstm_h24_relative_traj_alias_seed0",
        "hidden": 24,
        "relative": True,
        "trajectory_weight": 0.1,
        "alias_weight": 0.05,
        "dropout": (0.0, 0.0, 0.0, 0.0),
    },
    {
        "name": "hexkey_single_v2_D_10hz_chunk16_state20_lstm_h32_relative_traj_alias_moddrop_seed0",
        "hidden": 32,
        "relative": True,
        "trajectory_weight": 0.1,
        "alias_weight": 0.05,
        "dropout": (0.05, 0.05, 0.05, 0.05),
    },
)


def main() -> None:
    base = json.loads(BASE_CONFIG.read_text(encoding="utf-8"))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for spec in RUNS:
        cfg = copy.deepcopy(base)
        name = str(spec["name"])
        cfg["dataset"]["data_dir"] = str(DATASET_ROOT)
        cfg["dataset"]["task_filter"]["include_task_slugs"] = [TASK_SLUG]
        model = cfg["model"]
        model.update(
            {
                "state_encoder_hidden_dim": int(spec["hidden"]),
                "state_encoder_relative_history": bool(spec["relative"]),
                "state_trajectory_aux_weight": float(spec["trajectory_weight"]),
                "state_trajectory_lags": [1, 3, 7, 11, 19],
                "state_alias_aux_weight": float(spec["alias_weight"]),
                "state_alias_pose_temperature": 0.10,
                "state_alias_action_threshold": 0.10,
                "state_alias_cosine_margin": 0.20,
                "drop_external_camera_prob": float(spec["dropout"][0]),
                "drop_wrist_camera_prob": float(spec["dropout"][1]),
                "drop_all_vision_prob": float(spec["dropout"][2]),
                "drop_state_prob": float(spec["dropout"][3]),
            }
        )
        cfg["train"]["num_steps"] = 100_000
        cfg["train"]["save_every"] = 10_000
        cfg["logging"]["out_dir"] = str(RUN_ROOT / name)
        cfg["logging"]["wandb"]["run_name"] = name
        out_path = OUT_DIR / f"{name}.json"
        out_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        print(out_path)


if __name__ == "__main__":
    main()
