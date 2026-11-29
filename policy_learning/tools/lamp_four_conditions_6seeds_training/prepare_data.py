#!/usr/bin/env python3
"""Prepare all four absolute-action datasets from the single data release."""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

from common import ROOT, RUNS, SPEC, sha256


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=Path("../lamp_four_conditions_raw"))
    parser.add_argument("--group", choices=[g["id"] for g in SPEC["groups"]])
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if Path.cwd().resolve() != ROOT:
        parser.error("Run from the repository root")
    RUNS.mkdir(parents=True, exist_ok=True)
    converter = ROOT / SPEC["converter"]["path"]
    assert sha256(converter) == SPEC["converter"]["sha256"]
    # Reuse the already-tested full causal-window/absolute-action validator.
    path = ROOT / "tools/no_lampshade_haptic_state_training/prepare_data.py"
    module_spec = importlib.util.spec_from_file_location("lamp_data_validation", path)
    validator = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(validator)
    results = []
    for g in SPEC["groups"]:
        if args.group and g["id"] != args.group:
            continue
        batch = args.raw_root / g["batch"]
        metadata = json.loads((batch / "batch_metadata.json").read_text())
        selected = [e for e in metadata["episodes"] if e["status"] == "complete"]
        assert len(selected) == 50 and all(e["outcome"] == "success" for e in selected)
        for episode in selected:
            for name in ("robot_control.csv", "external.mp4", "wrist.mp4", "external_frames.csv", "wrist_frames.csv"):
                f = batch / episode["episode_id"] / name
                assert f.is_file() and f.stat().st_size, f"Extraction incomplete: {f}"
        if not args.validate_only and not (ROOT / g["data_dir"]).exists():
            subprocess.run([
                sys.executable, str(converter), str(batch), "--output-root", g["data_dir"],
                "--task-slug", g["task_slug"], "--task", g["task"],
                "--hz", "10", "--time-base", "grid", "--state-match", "latest", "--video-match", "latest",
                "--action-mode", "absolute", "--rotation-encoding", "quat", "--state-command-mode", "previous",
                "--distance-threshold-m", "0", "--rotation-threshold-deg", "0", "--downsample-stride", "1",
                "--force-window", "64", "--config-out", str(RUNS / f"converter_only_{g['id']}.json"),
            ], check=True)
        validator.ROOT = ROOT
        validator.SPEC = g
        result = validator.verify(args.raw_root)
        result["group"] = g["id"]
        report = json.loads((ROOT / g["data_dir"] / "conversion_report.json").read_text())
        assert [e["source_episode_id"] for e in report["episodes"] if e["demo_key"] in g["val_demo_keys"]] == g["val_episode_ids"]
        results.append(result)
        print(json.dumps(result), flush=True)
    name = "data_validation" + (f"_{args.group}" if args.group else "") + ".json"
    (RUNS / name).write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
