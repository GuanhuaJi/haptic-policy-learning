#!/usr/bin/env python
"""Generate 10 Hz Hexkey mix configs with a 20-frame state history."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path


HERE = Path(__file__).resolve().parent
BASE_DIR = HERE / "hexkey_mix_train_configs"
OUT_DIR = HERE / "state20_configs"
SEED = 0
# Hidden widths selected so the state-history encoder (including its 256-D
# output projection) lands near each requested order of magnitude.
VARIANTS = {
    "lstm": {
        "p1k": {"hidden_dim": 2, "num_layers": 1, "parameters": 876},
        "p10k": {"hidden_dim": 24, "num_layers": 1, "parameters": 9_808},
        "p100k": {"hidden_dim": 124, "num_layers": 1, "parameters": 99_208},
    },
    "mlp": {
        "p1k": {"hidden_dim": 2, "num_layers": 2, "parameters": 1_136},
        "p10k": {"hidden_dim": 22, "num_layers": 2, "parameters": 10_376},
        "p100k": {"hidden_dim": 165, "num_layers": 2, "parameters": 99_751},
    },
}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for encoder, scales in VARIANTS.items():
        for scale, variant in scales.items():
            base_name = f"hexkey_mix_A_10hz_chunk16_h1_seed{SEED}.json"
            cfg = json.loads((BASE_DIR / base_name).read_text(encoding="utf-8"))
            cfg = deepcopy(cfg)

            # FeatureDef.history excludes the current frame, so history=19
            # produces exactly 20 ordered states: t-19, ..., t.
            features = {feature["key"]: feature for feature in cfg["feature"]["features"]}
            features["state"]["history"] = 19
            # Retain the release recipe's two image/force observation steps.
            # The transformer now supports these windows independently.
            features["images"]["history"] = 1
            features["force"]["history"] = 1

            cfg["model"].update(
                {
                    "state_encoder_type": encoder,
                    "state_encoder_hidden_dim": variant["hidden_dim"],
                    "state_encoder_num_layers": variant["num_layers"],
                    "state_encoder_dropout": 0.0,
                }
            )
            # Match the established release protocol: 100k optimization steps
            # and use the final checkpoint for rollout evaluation.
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
                f"hexkey_mix_A_10hz_chunk16_state20_{encoder}_{scale}_seed{SEED}"
            )
            cfg["logging"]["out_dir"] = str(
                HERE / "artifacts" / "runs_hexkey_mix_state20" / run_name
            )
            cfg["logging"]["wandb"]["run_name"] = run_name
            (OUT_DIR / f"{run_name}.json").write_text(
                json.dumps(cfg, indent=2) + "\n", encoding="utf-8"
            )


if __name__ == "__main__":
    main()
