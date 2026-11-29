#!/usr/bin/env python3
"""Convert and validate the 40 selected successful non-haptic, no-lampshade episodes."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import cv2
import h5py
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SPEC = json.loads((HERE / "experiment.json").read_text())


def verify(raw_root: Path) -> dict:
    batch = raw_root / SPEC["batch"]
    meta = json.loads((batch / "batch_metadata.json").read_text())
    selected = [e for e in meta["episodes"] if e["status"] == "complete"]
    assert len(selected) == 40 and all(e["outcome"] == "success" for e in selected)
    data = ROOT / SPEC["data_dir"]
    report = json.loads((data / "conversion_report.json").read_text())
    assert report["selected_complete_episodes"] == len(report["episodes"]) == 40
    assert not report["skipped_complete_episodes"]
    assert report["action_mode"] == "absolute" and report["action_dim"] == 8
    assert report["rotation_encoding"] == "quat" and report["state_command_mode"] == "previous"
    assert report["state_match"] == report["video_match"] == "latest"
    assert report["hz"] == 10 and report["time_base"] == "grid"
    assert [e["source_episode_id"] for e in report["episodes"]] == [e["episode_id"] for e in selected]
    if SPEC["expected_samples"] is not None:
        assert report["total_samples"] == SPEC["expected_samples"]
    force_columns = ("corrected_Fx_N", "corrected_Fy_N", "corrected_Fz_N", "Tx_Nm", "Ty_Nm", "Tz_Nm")
    assert {e["episode_id"] for e in selected} == set(SPEC["original_demo_keys"])
    from policies.datasets.robot_datasetv2 import _stable_split_score
    val_keys = sorted(e["demo_key"] for e in report["episodes"] if _stable_split_score(split_seed=5, task_slug=SPEC["task_slug"], shard_id=0, demo_key=e["demo_key"]) < 0.1)
    assert val_keys == sorted(SPEC["val_demo_keys"])
    raw_rates, spans = [], []
    count = 0
    with h5py.File(data / SPEC["task_slug"] / "shards/shard_000.hdf5", "r") as h5:
        for episode in report["episodes"]:
            demo = h5["data"][episode["demo_key"]]
            n = episode["samples"]
            actions, force = demo["actions"][:], demo["obs/force_window"][:]
            assert actions.shape == (n, 8) and force.shape == (n, 64, 6)
            assert np.isfinite(actions).all() and np.isfinite(force).all()
            times = demo["timestamps"][:]
            assert np.all(np.diff(times) > 0)
            ep = batch / episode["source_episode_id"]
            with (ep / "robot_control.csv").open() as f:
                rows = list(csv.DictReader(f))
            raw_t = np.array([int(r["t_perf_ns"]) for r in rows], dtype=np.int64)
            assert np.all(np.diff(raw_t) > 0)
            raw_force = np.array([[float(r[k]) for k in force_columns] for r in rows], dtype=np.float32)
            assert np.isfinite(raw_force).all()
            sample_t = episode["trim_start_perf_ns"] + np.rint(times * 1e9).astype(np.int64)
            hi = np.searchsorted(raw_t, sample_t, side="right")
            assert (hi > 0).all()
            indices = np.maximum(0, hi[:, None] - 64 + np.arange(64)[None, :])
            np.testing.assert_array_equal(force, raw_force[indices])
            targets = np.array([[float(r[k]) for k in ("target_x_m", "target_y_m", "target_z_m")] for r in rows])
            np.testing.assert_allclose(actions[:, :3], targets[hi - 1], atol=1e-7, rtol=1e-6)
            # State yaw/gripper are prior commands, not the same-step targets.
            np.testing.assert_array_equal(demo["obs/robot0_eef_quat"][1:], actions[:-1, 3:7])
            np.testing.assert_array_equal(demo["obs/robot0_gripper_qpos"][1:, 0], actions[:-1, -1])
            raw_rates.append(float(1e9 / np.median(np.diff(raw_t))))
            spans.append(float(np.median((raw_t[63:] - raw_t[:-63]) / 1e9)))
            for camera in ("external", "wrist"):
                cap = cv2.VideoCapture(str(ep / f"{camera}.mp4"))
                ok, frame = cap.read()
                cap.release()
                assert ok and frame.size, (ep, camera)
            count += n
    assert count == report["total_samples"]
    return {"episodes": 40, "samples": count, "action_mode": "absolute", "force_shape": [64, 6],
            "train_episodes": SPEC["train_episodes"], "val_episodes": SPEC["val_episodes"],
            "median_raw_hz": float(np.median(raw_rates)), "median_force_window_span_s": float(np.median(spans)),
            "all_force_windows_match_causal_raw_history": True, "absolute_position_labels_match_raw_targets": True,
            "state_yaw_and_gripper_are_previous_commands": True, "all_success_video_pairs_readable": True}


def restore_original_ids():
    import re
    data = ROOT / SPEC["data_dir"]
    report = json.loads((data / "conversion_report.json").read_text())
    expected = SPEC["original_demo_keys"]
    assert {e["source_episode_id"] for e in report["episodes"]} == set(expected)
    mapping = {e["demo_key"]: expected[e["source_episode_id"]] for e in report["episodes"]}
    marker = data / "original_identity_mapping.json"
    if marker.exists():
        assert json.loads(marker.read_text()) == expected
        assert all(k == v for k, v in mapping.items())
        return
    def rewrite(value):
        if isinstance(value, dict): return {mapping.get(k,k): rewrite(v) for k,v in value.items()}
        if isinstance(value, list): return [rewrite(v) for v in value]
        if isinstance(value, str):
            if value in mapping: return mapping[value]
            return re.sub(r"/data/(demo_\d{6})(?=/|$)", lambda m: "/data/"+mapping.get(m[1],m[1]), value)
        return value
    with h5py.File(data / SPEC["task_slug"] / "shards/shard_000.hdf5", "r+") as h5:
        for key in mapping: h5.move("data/"+key,"data/tmp_"+key)
        for key,target in mapping.items(): h5.move("data/tmp_"+key,"data/"+target)
    for path in data.rglob("*.json"):
        value = json.loads(path.read_text())
        path.write_text(json.dumps(rewrite(value),indent=2)+"\n")
    marker.write_text(json.dumps(expected,indent=2)+"\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=Path("../fanuc_dataset_20261109_sd5_40"))
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if Path.cwd().resolve() != ROOT:
        parser.error("Run from the robopolicy repository root")
    out = ROOT / SPEC["run_root"]
    out.mkdir(parents=True, exist_ok=True)
    converter = ROOT / SPEC["converter"]["path"]
    assert hashlib.sha256(converter.read_bytes()).hexdigest() == SPEC["converter"]["sha256"]
    if not args.validate_only and not (ROOT / SPEC["data_dir"]).exists():
        subprocess.run([
            sys.executable, str(converter), str(args.raw_root / SPEC["batch"]),
            "--output-root", SPEC["data_dir"], "--task-slug", SPEC["task_slug"],
            "--task", "nonhaptic lampshade-removed demonstration", "--hz", "10",
            "--time-base", "grid", "--state-match", "latest", "--video-match", "latest",
            "--action-mode", "absolute", "--rotation-encoding", "quat", "--state-command-mode", "previous",
            "--distance-threshold-m", "0", "--rotation-threshold-deg", "0", "--downsample-stride", "1",
            "--force-window", "64", "--config-out", str(out / "converter_only.json"),
        ], check=True)
    restore_original_ids()
    result = verify(args.raw_root)
    result.update(selected_sample_std_mm=SPEC["selected_sample_std_mm"], train_sample_std_mm=SPEC["train_sample_std_mm"])
    (out / "data_validation.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
