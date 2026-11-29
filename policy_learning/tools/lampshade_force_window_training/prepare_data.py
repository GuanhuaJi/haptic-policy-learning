#!/usr/bin/env python3
"""Convert the four datasets and verify their episode/window/action metadata."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MANIFEST = json.loads((HERE / "experiments.json").read_text())


def verify(group: dict, raw_root: Path) -> dict:
    source = MANIFEST["sources"][group["source"]]
    batch = raw_root / source["batch"]
    meta = json.loads((batch / "batch_metadata.json").read_text())
    selected = [e for e in meta["episodes"] if e["status"] == "complete"]
    assert len(selected) == source["success"] == 50
    assert all(e["outcome"] == "success" for e in selected)
    data = ROOT / group["data_dir"]
    report = json.loads((data / "conversion_report.json").read_text())
    assert report["selected_complete_episodes"] == 50
    assert len(report["episodes"]) == 50 and not report["skipped_complete_episodes"]
    assert report["action_mode"] == group["action_mode"]
    assert report["state_command_mode"] == "previous"
    assert report["time_base"] == "grid" and report["hz"] == 10
    assert report["state_match"] == report["video_match"] == "latest"
    assert report["rotation_encoding"] == "quat" and report["action_dim"] == 8
    if source["expected_samples"] is not None:
        assert report["total_samples"] == source["expected_samples"]
    assert [e["source_episode_id"] for e in report["episodes"]] == [e["episode_id"] for e in selected]
    shard = data / group["task_slug"] / "shards/shard_000.hdf5"
    count = 0
    with h5py.File(shard, "r") as h5:
        for episode in report["episodes"]:
            demo = h5["data"][episode["demo_key"]]
            n = episode["samples"]
            force = demo["obs/force_window"][:]
            action = demo["actions"][:]
            assert force.shape == (n, group["force_window"], 6)
            assert action.shape == (n, 8)
            assert np.isfinite(force).all() and np.isfinite(action).all()
            assert np.all(np.diff(demo["timestamps"][:]) > 0)
            count += n
    assert count == report["total_samples"]
    return {"group": group["id"], "episodes": 50, "samples": count,
            "force_window": group["force_window"], "action_mode": group["action_mode"],
            "use_state": group["use_state"], "train_episodes": group["expected_train_episodes"],
            "val_episodes": group["expected_val_episodes"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=Path("../fanuc_lampshade_raw"))
    parser.add_argument("--group", choices=[g["id"] for g in MANIFEST["groups"]])
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if Path.cwd().resolve() != ROOT:
        parser.error("Run from the robopolicy repository root")
    groups = [g for g in MANIFEST["groups"] if not args.group or g["id"] == args.group]
    out = ROOT / "runs/lampshade_force_window"
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for group in groups:
        source = MANIFEST["sources"][group["source"]]
        batch = args.raw_root / source["batch"]
        meta = json.loads((batch / "batch_metadata.json").read_text())
        successful = [e for e in meta["episodes"] if e["status"] == "complete"]
        assert len(successful) == 50 and all(e["outcome"] == "success" for e in successful)
        if not args.validate_only and not (ROOT / group["data_dir"]).exists():
            converter = HERE / "convert_fanuc_batch_to_robopolicy.py"
            assert hashlib.sha256(converter.read_bytes()).hexdigest() == MANIFEST["converter"]["sha256"]
            subprocess.run([
                sys.executable, str(converter), str(batch),
                "--output-root", group["data_dir"], "--task-slug", group["task_slug"],
                "--task", f"{group['source']} lampshade demonstration",
                "--hz", "10", "--time-base", "grid", "--state-match", "latest",
                "--video-match", "latest", "--action-mode", group["action_mode"],
                "--rotation-encoding", "quat", "--state-command-mode", "previous",
                "--distance-threshold-m", "0", "--rotation-threshold-deg", "0",
                "--downsample-stride", "1", "--force-window", str(group["force_window"]),
                "--config-out", str(out / f"converter_only_{group['id']}.json"),
            ], check=True)
        # Existing datasets are verified, never silently overwritten or treated as complete.
        result = verify(group, args.raw_root)
        results.append(result)
        print(json.dumps(result), flush=True)
    suffix = f"_{args.group}" if args.group else ""
    (out / f"data_validation{suffix}.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
