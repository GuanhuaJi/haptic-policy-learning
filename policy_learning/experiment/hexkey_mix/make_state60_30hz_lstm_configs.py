#!/usr/bin/env python
"""Generate 30 Hz Hexkey mix LSTM configs with a 60-frame state history."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path


HERE = Path(__file__).resolve().parent
BASE_CONFIG = (
    HERE
    / "hexkey_mix_train_configs"
    / "hexkey_mix_B_30hz_chunk48_h1_seed0.json"
)
OUT_DIR = HERE / "state60_30hz_lstm_configs"
VARIANTS = {
    "p1k": {"hidden_dim": 2, "parameters": 876},
    "p10k": {"hidden_dim": 24, "parameters": 9_808},
}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    base = json.loads(BASE_CONFIG.read_text(encoding="utf-8"))

    for scale, variant in VARIANTS.items():
        cfg = deepcopy(base)
        features = {
            feature["key"]: feature for feature in cfg["feature"]["features"]
        }

        # FeatureDef.history excludes the current frame. history=59 therefore
        # yields t-59, ..., t: 60 states spanning 2 seconds at 30 Hz.
        features["state"]["history"] = 59
        features["images"]["history"] = 1
        features["force"]["history"] = 1

        cfg["model"].update(
            {
                "state_encoder_type": "lstm",
                "state_encoder_hidden_dim": variant["hidden_dim"],
                "state_encoder_num_layers": 1,
                "state_encoder_dropout": 0.0,
            }
        )
        cfg["train"].update(
            {
                "num_steps": 100_000,
                "eval_every": 1_000,
                "eval_num_batches": 5,
                "save_every": 10_000,
                "keep_last_checkpoints": 3,
            }
        )

        run_name = (
            f"hexkey_mix_B_30hz_chunk48_state60_lstm_{scale}_seed0"
        )
        cfg["logging"]["out_dir"] = str(
            HERE / "artifacts" / "runs_hexkey_mix_state60_30hz" / run_name
        )
        cfg["logging"]["wandb"]["run_name"] = run_name
        (OUT_DIR / f"{run_name}.json").write_text(
            json.dumps(cfg, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
