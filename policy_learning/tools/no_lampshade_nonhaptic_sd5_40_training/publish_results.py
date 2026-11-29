#!/usr/bin/env python3
"""Verify three 100K-step final models and complete the pre-created release."""
from __future__ import annotations

import argparse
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
SPEC = json.loads((HERE / "experiment.json").read_text())
RUNS = ROOT / SPEC["run_root"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def validate_seed(seed: int) -> list[tuple[Path, str]]:
    planned = load_run_config(HERE / f"seed{seed}.json").to_json_dict()
    run = ROOT / planned["logging"]["out_dir"]
    config = run / "run_config.resolved.json"
    actual = load_run_config(config).to_json_dict()
    assert actual == planned, f"Unexpected configuration: {run}"
    checkpoint = run / "checkpoints/ckpt_final.pt"
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert ckpt["step"] == SPEC["steps"] == 100000, f"Incomplete run: {run}"
    assert json.loads(json.dumps(ckpt["run_config"])) == json.loads(json.dumps(actual))
    assert actual["seed"] == seed and actual["model"]["use_state"] and actual["model"]["use_force"]
    assert actual["model"]["force_window"] == 64
    assert ckpt["model_state_dict"] and ckpt["processor_stats"]
    assert all(torch.isfinite(t).all().item() for t in ckpt["model_state_dict"].values() if torch.is_floating_point(t))
    del ckpt
    print(f"Verified seed {seed}: 100000 steps, state + force, absolute actions", flush=True)
    stem = f"{SPEC['asset_prefix']}_seed{seed}"
    return [(checkpoint, f"{stem}_ckpt_final.pt"), (config, f"{stem}.json")]


def remote_release() -> dict:
    return json.loads(subprocess.check_output([
        "gh", "api", f"repos/{SPEC['repo']}/releases/tags/{SPEC['model_release_tag']}"
    ], text=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--seed", type=int, choices=SPEC["seeds"], help="Validate one seed with --check-only")
    args = parser.parse_args()
    if Path.cwd().resolve() != ROOT:
        parser.error("Run from the robopolicy repository root")
    if args.seed is not None and not args.check_only:
        parser.error("--seed requires --check-only; publication requires all three completed seeds")
    commit = (RUNS / "training_commit.txt").read_text().strip()
    assert re.fullmatch(r"[0-9a-f]{40}", commit)
    pairs = []
    for seed in SPEC["seeds"] if args.seed is None else [args.seed]:
        pairs.extend(validate_seed(seed))
    if args.check_only:
        return
    assert len(pairs) == 6
    stage = RUNS / "release_assets"
    stage.mkdir(parents=True, exist_ok=True)
    assert not {p.name for p in stage.iterdir()} - {name for _, name in pairs}
    local = {}
    for source, name in pairs:
        target = stage / name
        digest = sha256(source)
        if target.exists():
            assert sha256(target) == digest, f"Conflicting staged asset: {name}"
        else:
            shutil.copy2(source, target)
        local[name] = {"size": source.stat().st_size, "digest": f"sha256:{digest}"}

    def verify_remote(release: dict, complete: bool) -> dict:
        assets = {a["name"]: a for a in release["assets"]}
        assert not assets.keys() - local.keys(), "Unexpected remote assets"
        if complete:
            assert assets.keys() == local.keys(), "Missing remote assets"
        for name, asset in assets.items():
            assert all(asset.get(k) == v for k, v in local[name].items()), f"Remote asset conflict: {name}"
        return assets

    existing = verify_remote(remote_release(), complete=False)
    missing = [str(stage / name) for name in local if name not in existing]
    if missing:
        subprocess.run(["gh", "release", "upload", SPEC["model_release_tag"], *missing,
                        "--repo", SPEC["repo"]], check=True)
    verify_remote(remote_release(), complete=True)
    notes = ["# FANUC85: non-haptic, lampshade removed, height-SD<=5mm 40-demo subset", "",
             f"Actual training commit: `{commit}`. Seeds 0/1/2, trained from scratch for 100,000 steps each.",
             f"Source batch `{SPEC['batch']}`: 40 selected successful recordings only; {SPEC['train_episodes']} train / {SPEC['val_episodes']} validation episodes, same split across all seeds. Discarded/incomplete recordings excluded.",
             "Both cameras + 20-frame state LSTM + measured force/torque. Absolute XYZ/yaw targets, quaternion rotation, absolute gripper holding target. Previous-command yaw/gripper in the input state. 10 Hz, chunk 16, raw force window 64 (~0.5 s at ~125 Hz), batch 16, AMP, frozen DINOv2-small, LR 1e-4, cosine decay, 500-step warmup.",
             "Selected40 contact-height sample SD 4.955 mm; after preserving the previous validation split, the36 training episodes have SD 5.095 mm and four validation episodes 3.853 mm. The <=5mm criterion is for the full selected40, not the training split alone.",
             "Collection condition (non-haptic / no lampshade) supplied by the requester. Offline validation metrics are not physical robot rollout success rates.", "",
             f"Data mirror: https://github.com/{SPEC['repo']}/releases/tag/{SPEC['data_release_tag']}",
             f"Original source: {SPEC['source_release']}",
             "The fixed tag anchors the handoff revision; the actual training commit is recorded above. Earlier model releases are separate.",
             "", "## Asset SHA-256", ""]
    notes.extend(f"- `{name}`: `{data['digest'][7:]}`" for name, data in local.items())
    notes_path = RUNS / "release_notes.md"
    notes_path.write_text("\n".join(notes) + "\n")
    subprocess.run(["gh", "release", "edit", SPEC["model_release_tag"], "--repo", SPEC["repo"],
                    "--prerelease=false", "--latest=false", "--title",
                    "FANUC85 non-haptic/no shade: SD5 40 demos, state20/fw64, 3 seeds at 100K",
                    "--notes-file", str(notes_path)], check=True)
    final = remote_release()
    verify_remote(final, complete=True)
    assert not final["draft"] and not final["prerelease"]
    print(final["html_url"], flush=True)


if __name__ == "__main__":
    main()
