#!/usr/bin/env python3
"""Upload completed new groups, preserving the nine reused models."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess

from common import ROOT, RUNS, SPEC, all_asset_names, check_existing_assets, release, sha256, validate_new


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--group", choices=[g["id"] for g in SPEC["groups"]])
    p.add_argument("--check-only", action="store_true")
    args = p.parse_args()
    if Path.cwd().resolve() != ROOT:
        p.error("Run from repository root")
    commit = (RUNS / "training_commit.txt").read_text().strip()
    assert re.fullmatch(r"[0-9a-f]{40}", commit)
    remote = release()
    check_existing_assets(remote)
    pairs = []
    for g in SPEC["groups"]:
        if args.group and g["id"] != args.group:
            continue
        for seed in g["new_seeds"]:
            pairs.extend(validate_new(g["id"], seed))
    if args.check_only:
        return
    stage = RUNS / "release_assets"
    stage.mkdir(parents=True, exist_ok=True)
    local = {}
    for source, name in pairs:
        target = stage / name
        digest = sha256(source)
        if target.exists():
            assert sha256(target) == digest, f"Conflicting local asset: {name}"
        else:
            shutil.copy2(source, target)
        local[name] = {"size": target.stat().st_size, "digest": f"sha256:{digest}"}

    def check(release_info: dict, required: bool) -> dict:
        check_existing_assets(release_info)
        assets = {a["name"]: a for a in release_info["assets"]}
        for name, expected in local.items():
            if name not in assets:
                assert not required, f"Missing uploaded asset: {name}"
            else:
                assert all(assets[name].get(k) == v for k, v in expected.items()), f"Conflicting remote asset: {name}"
        return assets

    assets = check(remote, required=False)
    missing = [str(stage / name) for name in local if name not in assets]
    if missing:
        subprocess.run(["gh", "release", "upload", SPEC["model_release_tag"], *missing,
                        "--repo", SPEC["repo"]], check=True)
    remote = release()
    assets = check(remote, required=True)
    completed = []
    for g in SPEC["groups"]:
        prefix = f"lamp_{g['id']}_state20_fw64_seed"
        completed.append((g, sum(prefix + str(seed) + "_ckpt_final.pt" in assets and
                                 prefix + str(seed) + ".json" in assets for seed in SPEC["all_seeds"])))
    complete = assets.keys() == all_asset_names()
    if complete:
        # Before declaring all 24 delivered, recheck every new local final run,
        # including groups uploaded during earlier stages of this scheduler.
        for g in SPEC["groups"]:
            for seed in g["new_seeds"]:
                for source, name in validate_new(g["id"], seed):
                    assert assets[name]["size"] == source.stat().st_size
                    assert assets[name]["digest"] == "sha256:" + sha256(source), name
    notes = ["# FANUC85 lamp task: four conditions, six state-conditioned models each", "",
             f"Status: {len(assets)//2}/24 checkpoint/config pairs available.",
             f"New-training commit: `{commit}`. The fixed tag anchors the handoff and must not be moved.", "",
             "| Priority | Condition | Available models | New seeds | Train / validation episodes |",
             "| ---: | --- | ---: | --- | --- |"]
    for g, count in completed:
        notes.append(f"| {g['priority']} | {g['id']} | {count}/6 | {g['new_seeds']} | {g['train_episodes']} / {g['val_episodes']} |")
    notes.extend(["", "All models: both cameras + state20 LSTM + raw force window64 (~0.5s), absolute quaternion pose/gripper actions, 10Hz, chunk16, batch16, frozen DINOv2-small, AMP, LR1e-4, cosine decay with 500-step warmup, 100K steps from scratch. The nine existing seeds0/1/2 remain byte-identical to their source releases; only the 15 listed new seeds are trained by this handoff.",
                  "", f"All four datasets: https://github.com/{SPEC['repo']}/releases/tag/{SPEC['data_release_tag']}",
                  "", "## Reused models and provenance", ""])
    for model in SPEC["existing_models"]:
        notes.append(f"- {model['group']} seed {model['seed']}: {model['source_release_url']} (SHA-256 and original embedded config preserved)")
    notes.extend(["", "Existing source details and original filenames are recorded in the checked-in experiment.json. The old non-haptic/shade config has camera_ablation=none; the omitted field in new configs has the same default behavior. Offline validation is not robot rollout success rate. Training is split by whole trajectory, not frames. Normalization retains the current repo behavior (statistics from the full converted dataset); validation trajectories are withheld from optimizer updates.",
                  "", "## Uploaded asset SHA-256", ""])
    notes.extend(f"- `{name}`: `{a.get('digest', '')}`" for name, a in sorted(assets.items()))
    path = RUNS / "release_notes.md"
    path.write_text("\n".join(notes) + "\n")
    subprocess.run(["gh", "release", "edit", SPEC["model_release_tag"], "--repo", SPEC["repo"],
                    f"--prerelease={'false' if complete else 'true'}", "--latest=false",
                    "--title", f"FANUC85 four conditions: {len(assets)//2}/24 state20-fw64-absolute models",
                    "--notes-file", str(path)], check=True)
    final = release()
    check(final, required=True)
    assert not final["draft"] and final["prerelease"] == (not complete)
    print(final["html_url"], flush=True)


if __name__ == "__main__":
    main()
