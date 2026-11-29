#!/usr/bin/env python3
"""Validate all 12 final runs, then upload their 24 assets to the fixed release."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess

import torch

from policies.config import load_run_config

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MANIFEST = json.loads((HERE / "experiments.json").read_text())
RUNS = ROOT / "runs/lampshade_force_window"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def comparable(config: dict) -> dict:
    result = copy.deepcopy(config)
    # These machine-specific fields may differ; architecture/training must match.
    result["dataset"].pop("data_dir", None)
    result["logging"].pop("out_dir", None)
    result["train"].pop("device", None)
    return result


def gh_json(*args: str) -> dict:
    return json.loads(subprocess.check_output(["gh", *args], text=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="Validate local final runs without staging or uploading")
    args = parser.parse_args()
    if Path.cwd().resolve() != ROOT:
        parser.error("Run from the robopolicy repository root")
    commit = (RUNS / "training_commit.txt").read_text().strip()
    assert re.fullmatch(r"[0-9a-f]{40}", commit), "Record the actual training commit first"
    pairs = []
    for group in MANIFEST["groups"]:
        for seed in MANIFEST["seeds"]:
            expected = load_run_config(HERE / "configs" / group["id"] / f"seed{seed}.json").to_json_dict()
            run = ROOT / expected["logging"]["out_dir"]
            resolved_path = run / "run_config.resolved.json"
            resolved = load_run_config(resolved_path).to_json_dict()
            assert comparable(resolved) == comparable(expected), f"Config mismatch: {run}"
            assert resolved["seed"] == seed and resolved["train"]["num_steps"] == MANIFEST["steps"]
            checkpoint_path = run / "checkpoints/ckpt_final.pt"
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            assert checkpoint["step"] == MANIFEST["steps"], f"Incomplete run: {run}"
            assert checkpoint["run_config"] == resolved, f"Checkpoint/config mismatch: {run}"
            assert checkpoint["model_state_dict"] and checkpoint["processor_stats"]
            assert all(torch.isfinite(t).all().item() for t in checkpoint["model_state_dict"].values() if torch.is_floating_point(t))
            del checkpoint
            stem = f"lampshade_{group['id']}_seed{seed}"
            pairs.extend([(checkpoint_path, f"{stem}_ckpt_final.pt"), (resolved_path, f"{stem}.json")])
            print(f"Verified {group['id']} seed {seed}: 100000 steps", flush=True)
    assert len(pairs) == 24
    if args.check_only:
        return
    staging = RUNS / "release_assets"
    staging.mkdir(parents=True, exist_ok=True)
    expected_names = {name for _, name in pairs}
    assert not {p.name for p in staging.iterdir()} - expected_names, "Unexpected staged assets"
    local = {}
    for source, name in pairs:
        target = staging / name
        source_digest = digest(source)
        if target.exists():
            assert digest(target) == source_digest, f"Conflicting staged file: {target}"
        else:
            shutil.copy2(source, target)
        local[name] = {"size": target.stat().st_size, "digest": f"sha256:{source_digest}"}
    repo, tag = MANIFEST["repo"], MANIFEST["model_release_tag"]
    endpoint = f"repos/{repo}/releases/tags/{tag}"
    release = gh_json("api", endpoint)
    remote = {a["name"]: a for a in release["assets"]}
    assert not remote.keys() - local.keys(), "Unexpected assets in result release"
    for name in remote:
        assert all(remote[name].get(k) == v for k, v in local[name].items()), f"Conflicting remote asset: {name}"
    missing = [str(staging / name) for name in local if name not in remote]
    if missing:
        subprocess.run(["gh", "release", "upload", tag, *missing, "--repo", repo], check=True)
    release = gh_json("api", endpoint)
    remote = {a["name"]: a for a in release["assets"]}
    assert remote.keys() == local.keys()
    for name in local:
        assert all(remote[name].get(k) == v for k, v in local[name].items()), f"Upload verification failed: {name}"
    notes = ["# FANUC85 lampshade: 12 final policies", "",
             f"Training commit: `{commit}`. Each model trained from scratch for 100,000 steps; seeds 0, 1, 2 per group.",
             "", "| Demonstrations | Force frames | State input | Actions | Train / val episodes |",
             "| --- | ---: | --- | --- | --- |"]
    for g in MANIFEST["groups"]:
        notes.append(f"| {g['source']} | {g['force_window']} | {g['use_state']} | {g['action_mode']} | {g['expected_train_episodes']} / {g['expected_val_episodes']} |")
    notes.extend(["", "Both cameras and measured force/torque enabled in all models. 10 Hz actions, chunk 16, batch 16, frozen DINOv2-small, LR 1e-4, AMP. Each source contributes exactly its 50 successful demonstrations, partitioned into train/validation; failures/incomplete recordings excluded.",
                  "64/256 raw samples at approximately 125 Hz cover approximately 0.5/2 seconds. These are causal raw histories, before 10 Hz resampling. Delta XYZ is target minus measured position; delta yaw is relative to the previous kept command; gripper remains an absolute holding target. State-enabled model uses a 20-frame LSTM history and absolute pose targets.",
                  "", f"Mirrored source data: https://github.com/{repo}/releases/tag/{MANIFEST['data_release_tag']}",
                  "Original sources:", *[s["source_release"] for s in MANIFEST["sources"].values()],
                  "", "Offline validation metrics are not robot rollout success rates. Earlier model releases remain separate. The fixed release tag anchors the handoff; the actual training commit is recorded above.",
                  "", "## Asset SHA-256", ""])
    notes.extend(f"- `{name}`: `{info['digest'][7:]}`" for name, info in local.items())
    notes_path = RUNS / "release_notes.md"
    notes_path.write_text("\n".join(notes) + "\n")
    subprocess.run(["gh", "release", "edit", tag, "--repo", repo, "--prerelease=false", "--latest=false",
                    "--title", "FANUC85 lampshade: haptic/state/force-window comparison, 12 models at 100K",
                    "--notes-file", str(notes_path)], check=True)
    final = gh_json("api", endpoint)
    assert not final["draft"] and not final["prerelease"]
    assert {a["name"]: (a["size"], a["digest"]) for a in final["assets"]} == {
        name: (info["size"], info["digest"]) for name, info in local.items()}
    print(final["html_url"], flush=True)


if __name__ == "__main__":
    main()
