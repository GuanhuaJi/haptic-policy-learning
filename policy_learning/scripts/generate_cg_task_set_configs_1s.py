#!/usr/bin/env python3
"""
Generate per-task-set training config JSONs for CG (1s) tasks.

Inputs (by default, relative to repo root):
- src/policies/config/cg_task_set/1s/task_set.json
    {
      "<set_name>": { "train": ["put cross into bin", ...], "eval": [...] },
      ...
    }
- src/policies/config/cg_task_set/1s/l4_1s_S_transformer_cross.json (template)

For each set_name, we write:
  src/policies/config/cg_task_set/1s/l4_1s_<set_name>_transformer_cross.json

Edits applied:
- dataset.task_filter.include_task_slugs = ["cross_into_bin", ...] from the TRAIN list
- logging.out_dir includes set name + seed
- logging.wandb.run_name includes set name + seed
"""

from __future__ import annotations

import argparse
import copy
import json
import re
from pathlib import Path
from typing import Dict, List


PUT_RE = re.compile(r"^\s*put\s+([a-zA-Z0-9_]+)\s+into\s+([a-zA-Z0-9_]+)\s*$")


def to_task_slug(put_task: str) -> str:
    """
    Convert: "put cross into mug_no_handle" -> "cross_into_mug_no_handle"
    """
    m = PUT_RE.match(put_task)
    if not m:
        raise ValueError(
            f"Unrecognized task string '{put_task}'. Expected format like: 'put <obj> into <container>'."
        )
    obj, container = m.group(1), m.group(2)
    return f"{obj}_into_{container}"


def repo_root_from_this_file() -> Path:
    # scripts/ is directly under repo root
    return Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Generate cg_task_set/1s config JSONs for each task set in task_set.json."
    )
    ap.add_argument(
        "--cg_dir",
        type=str,
        default=None,
        help="Folder containing task_set.json and the template config (default: src/policies/config/cg_task_set/1s)",
    )
    ap.add_argument(
        "--template",
        type=str,
        default="l4_1s_S_transformer_cross.json",
        help="Template filename inside cg_dir (default: l4_1s_S_transformer_cross.json)",
    )
    ap.add_argument(
        "--sets",
        type=str,
        default=None,
        help="Comma-separated set names to generate (default: all sets in task_set.json)",
    )
    args = ap.parse_args()

    repo_root = repo_root_from_this_file()
    cg_dir = Path(args.cg_dir) if args.cg_dir is not None else (repo_root / "src/policies/config/cg_task_set/1s")
    task_set_path = cg_dir / "task_set.json"
    template_path = cg_dir / args.template

    task_sets: Dict[str, Dict[str, List[str]]] = json.loads(task_set_path.read_text(encoding="utf-8"))
    template_cfg = json.loads(template_path.read_text(encoding="utf-8"))

    if args.sets is None:
        set_names = sorted(task_sets.keys())
    else:
        set_names = [s.strip() for s in args.sets.split(",") if s.strip()]
        missing = [s for s in set_names if s not in task_sets]
        if missing:
            raise SystemExit(f"Set(s) not found in {task_set_path}: {missing}. Available: {sorted(task_sets.keys())}")

    seed = int(template_cfg.get("seed", 0))

    written = 0
    for set_name in set_names:
        train_put_tasks = task_sets[set_name].get("train", [])
        include_task_slugs = [to_task_slug(t) for t in train_put_tasks]

        cfg = copy.deepcopy(template_cfg)
        cfg.setdefault("dataset", {}).setdefault("task_filter", {})["include_task_slugs"] = include_task_slugs

        run_base = f"l4_1s_{set_name}_transformer_cross_seed{seed}"
        cfg.setdefault("logging", {})["out_dir"] = f"runs/{run_base}"
        cfg.setdefault("logging", {}).setdefault("wandb", {})["run_name"] = run_base

        out_path = cg_dir / f"l4_1s_{set_name}_transformer_cross.json"
        out_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        written += 1

    print(f"Wrote {written} config file(s) into {cg_dir}")


if __name__ == "__main__":
    main()

