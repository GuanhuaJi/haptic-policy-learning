#!/usr/bin/env python
"""Generate paired state60 LSTM configs for the bolt-focused external crop."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path


HERE = Path(__file__).resolve().parent
BASE_DIR = HERE / "state60_30hz_lstm_configs"
OUT_DIR = HERE / "state60_30hz_extcrop320_lstm_configs"
DATASET_SLUG = "fanuc85_hexkey_mix_30hz_fw64_extcrop320"
TASK_SLUG = "fanuc85_hexkey_mix_30hz_fw64"
EXTERNAL_CROP_XYWH = [160, 160, 320, 320]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for scale in ("p1k", "p10k"):
        base_name = f"hexkey_mix_B_30hz_chunk48_state60_lstm_{scale}_seed0.json"
        cfg = deepcopy(json.loads((BASE_DIR / base_name).read_text(encoding="utf-8")))

        cfg["dataset"]["data_dir"] = str(HERE.parents[1] / "datasets" / DATASET_SLUG)
        cfg["dataset"]["task_filter"]["include_task_slugs"] = [TASK_SLUG]
        cfg["model"]["external_crop_xywh"] = EXTERNAL_CROP_XYWH

        run_name = (
            f"hexkey_mix_B_30hz_chunk48_state60_lstm_{scale}_seed0_extcrop320"
        )
        cfg["logging"]["out_dir"] = str(
            HERE
            / "artifacts"
            / "runs_hexkey_mix_state60_30hz_extcrop320"
            / run_name
        )
        cfg["logging"]["wandb"]["run_name"] = run_name
        (OUT_DIR / f"{run_name}.json").write_text(
            json.dumps(cfg, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
