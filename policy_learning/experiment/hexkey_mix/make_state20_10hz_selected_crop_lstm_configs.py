#!/usr/bin/env python
"""Generate 10 Hz, 20-state LSTM configs for the user-selected crop."""

from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path


HERE = Path(__file__).resolve().parent
BASE_DIR = HERE / "state20_configs"
OUT_DIR = HERE / "state20_10hz_selected_crop_lstm_configs"
DATASET_DIR = HERE.parents[1] / "datasets/fanuc85_hexkey_mix_10hz_fw64_extcrop_selected"
TASK_SLUG = "fanuc85_hexkey_mix_10hz_fw64"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    crop_xywh = [int(value) for value in selection["crop_xywh"]]
    if len(crop_xywh) != 4 or crop_xywh[2] != crop_xywh[3] or crop_xywh[2] <= 224:
        raise ValueError(f"Invalid selected crop: {crop_xywh}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for scale in ("p1k", "p10k"):
        base_name = f"hexkey_mix_A_10hz_chunk16_state20_lstm_{scale}_seed0.json"
        cfg = deepcopy(json.loads((BASE_DIR / base_name).read_text(encoding="utf-8")))
        cfg["dataset"]["data_dir"] = str(DATASET_DIR)
        cfg["dataset"]["task_filter"]["include_task_slugs"] = [TASK_SLUG]
        # Training frames are already cropped in the derived dataset. This field
        # records the source-space crop for identical runtime preprocessing.
        cfg["model"]["external_crop_xywh"] = crop_xywh

        run_name = (
            f"hexkey_mix_A_10hz_chunk16_state20_lstm_{scale}_seed0_extcrop_selected"
        )
        cfg["logging"]["out_dir"] = str(
            HERE
            / "artifacts"
            / "runs_hexkey_mix_state20_10hz_extcrop_selected"
            / run_name
        )
        cfg["logging"]["wandb"]["run_name"] = run_name
        (OUT_DIR / f"{run_name}.json").write_text(
            json.dumps(cfg, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
