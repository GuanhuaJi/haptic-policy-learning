"""Shared manifest/config/checkpoint checks for the four-condition handoff."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SPEC = json.loads((HERE / "experiment.json").read_text())
RUNS = ROOT / SPEC["run_root"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def group_spec(name: str) -> dict:
    return next(g for g in SPEC["groups"] if g["id"] == name)


def config_path(group: str, seed: int) -> Path:
    return HERE / "configs" / group / f"seed{seed}.json"


def asset_name(group: str, seed: int, checkpoint: bool) -> str:
    prefix = f"lamp_{group}_state20_fw64_seed{seed}"
    return prefix + ("_ckpt_final.pt" if checkpoint else ".json")


def all_asset_names() -> set[str]:
    return {asset_name(g["id"], s, ckpt) for g in SPEC["groups"]
            for s in SPEC["all_seeds"] for ckpt in (True, False)}


def release() -> dict:
    return json.loads(subprocess.check_output([
        "gh", "api", f"repos/{SPEC['repo']}/releases/tags/{SPEC['model_release_tag']}"
    ], text=True))


def check_existing_assets(remote: dict) -> None:
    assets = {a["name"]: a for a in remote["assets"]}
    assert not assets.keys() - all_asset_names(), "Unexpected assets in consolidated result release"
    for model in SPEC["existing_models"]:
        for kind in ("checkpoint", "config"):
            expected = model[kind]
            actual = assets.get(expected["name"])
            assert actual is not None, f"Missing reused model asset: {expected['name']}"
            assert actual["size"] == expected["size"] and actual["digest"] == expected["digest"], expected["name"]


def validate_new(group: str, seed: int) -> list[tuple[Path, str]]:
    import torch
    from policies.config import load_run_config

    g = group_spec(group)
    assert seed in g["new_seeds"], "Reused seeds must not be retrained"
    planned = load_run_config(config_path(group, seed)).to_json_dict()
    run = ROOT / planned["logging"]["out_dir"]
    resolved_path = run / "run_config.resolved.json"
    actual = load_run_config(resolved_path).to_json_dict()
    assert planned == actual, f"Run/config mismatch: {group} seed {seed}"
    checkpoint_path = run / "checkpoints/ckpt_final.pt"
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    assert ckpt["step"] == SPEC["steps"] == 100000, f"Incomplete run: {group} seed {seed}"
    assert ckpt["run_config"] == actual
    assert actual["seed"] == seed and actual["model"]["use_state"] and actual["model"]["use_force"]
    assert actual["model"]["force_window"] == 64
    assert ckpt["processor_stats"] and ckpt["model_state_dict"]
    assert all(torch.isfinite(t).all().item() for t in ckpt["model_state_dict"].values() if torch.is_floating_point(t))
    print(f"Verified {group} seed {seed}, step 100000", flush=True)
    return [(checkpoint_path, asset_name(group, seed, True)),
            (resolved_path, asset_name(group, seed, False))]
