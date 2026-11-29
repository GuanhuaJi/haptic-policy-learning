#!/usr/bin/env python
"""
Generate a folder of RunConfig JSONs for simple sweeps (e.g. random seeds).

Why this exists:
  - training entrypoints currently take only `--config`
  - RunConfig is strict (extra="forbid"), so "edit JSON + run once" gets painful
  - a generated-configs folder is explicit, reproducible, and easy to rerun
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any


def _parse_value(s: str) -> Any:
    """Parse CLI values as JSON when possible, else treat as a raw string."""
    try:
        return json.loads(s)
    except Exception:
        return s


def _set_dotted(cfg: dict[str, Any], dotted_key: str, value: Any) -> None:
    parts = dotted_key.split(".")
    cur: Any = cfg
    for p in parts[:-1]:
        if not isinstance(cur, dict) or p not in cur:
            raise KeyError(f"Missing key while setting {dotted_key!r}: {p!r}")
        cur = cur[p]
    if not isinstance(cur, dict):
        raise KeyError(f"Cannot set {dotted_key!r}: parent is not a dict")
    cur[parts[-1]] = value


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--base", type=str, required=True, help="Path to a base RunConfig JSON.")
    p.add_argument("--out_dir", type=str, required=True, help="Folder to write generated configs into.")
    p.add_argument("--seeds", type=str, required=True, help='Comma-separated seeds, e.g. "0,1,2,3".')

    p.add_argument("--seed_key", type=str, default="seed", help="Dotted key to write the seed into.")
    p.add_argument(
        "--out_dir_key",
        type=str,
        default="logging.out_dir",
        help="Dotted key for the per-run output directory.",
    )
    p.add_argument(
        "--run_name_key",
        type=str,
        default="logging.wandb.run_name",
        help="Dotted key for the per-run W&B run name.",
    )
    p.add_argument(
        "--out_dir_template",
        type=str,
        default="{base_out_dir}/seed_{seed:03d}",
        help="Template for logging.out_dir. Available: seed, base_out_dir, base_run_name.",
    )
    p.add_argument(
        "--run_name_template",
        type=str,
        default="{base_run_name}_seed_{seed:03d}",
        help="Template for wandb.run_name. Available: seed, base_out_dir, base_run_name.",
    )
    p.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Apply an additional dotted-key override to every generated config (repeatable). "
             "VALUE is parsed as JSON when possible.",
    )
    return p


def main() -> None:
    args = build_parser().parse_args()
    base_path = Path(args.base)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    base_cfg = json.loads(base_path.read_text(encoding="utf-8"))
    base_out_dir = str(base_cfg.get("logging", {}).get("out_dir", "runs/robot_flow_train"))
    base_run_name = str(base_cfg.get("logging", {}).get("wandb", {}).get("run_name", "")).strip()
    if not base_run_name:
        base_run_name = base_path.stem

    seeds = [int(s.strip()) for s in str(args.seeds).split(",") if s.strip() != ""]
    if not seeds:
        raise ValueError("No seeds parsed from --seeds.")

    extra_sets: list[tuple[str, Any]] = []
    for kv in args.set:
        if "=" not in kv:
            raise ValueError(f"Expected KEY=VALUE for --set, got {kv!r}")
        k, v = kv.split("=", 1)
        extra_sets.append((k.strip(), _parse_value(v.strip())))

    manifest: list[dict[str, Any]] = []
    for seed in seeds:
        cfg = copy.deepcopy(base_cfg)

        _set_dotted(cfg, args.seed_key, int(seed))

        fmt_ctx = {
            "seed": int(seed),
            "base_out_dir": base_out_dir,
            "base_run_name": base_run_name,
        }
        out_dir_value = args.out_dir_template.format(**fmt_ctx)
        run_name_value = args.run_name_template.format(**fmt_ctx)

        _set_dotted(cfg, args.out_dir_key, out_dir_value)
        _set_dotted(cfg, args.run_name_key, run_name_value)

        for k, v in extra_sets:
            _set_dotted(cfg, k, v)

        cfg_path = out_dir / f"cfg_seed_{seed:03d}.json"
        cfg_path.write_text(json.dumps(cfg, indent=2, sort_keys=False) + "\n", encoding="utf-8")
        manifest.append(
            {
                "seed": int(seed),
                "config_path": str(cfg_path),
                "logging.out_dir": out_dir_value,
                "logging.wandb.run_name": run_name_value,
            }
        )

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(manifest)} configs to {out_dir}")


if __name__ == "__main__":
    main()

