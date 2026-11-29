#!/usr/bin/env python3
"""
Generate a single JSON file containing train/eval task sets from shorthand
definitions in tasks.md.

Encoding:
- object id 0/1/2/3 => cross/cube/cylinder/milk
- container id 0/1/2/3 => bin/mug/plate/mug_no_handle

Example in tasks.md:
  Sfull = [00,01,11,12,22,23,33,30]

Train = chosen set (e.g. Sfull)
Eval  = all 4x4 combinations not in train

Output JSON (minimal):
  {
    "<set_name>": {"train": [...], "eval": [...]},
    ...
  }
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple


OBJECTS: List[str] = ["cross", "cube", "cylinder", "milk"]
CONTAINERS: List[str] = ["bin", "mug", "plate", "mug_no_handle"]


@dataclass(frozen=True)
class TaskItem:
    obj_idx: int
    container_idx: int

    @property
    def code(self) -> str:
        return f"{self.obj_idx}{self.container_idx}"

    @property
    def obj(self) -> str:
        return OBJECTS[self.obj_idx]

    @property
    def container(self) -> str:
        return CONTAINERS[self.container_idx]

    def task_string(self) -> str:
        # User requested: "put a into b" (no "place")
        return f"put {self.obj} into {self.container}"


def parse_set_definitions(tasks_md_text: str) -> Dict[str, List[str]]:
    """
    Parse lines like:
      Sfull = [00,01,11]
    into:
      {"Sfull": ["00","01","11"]}
    """
    defs: Dict[str, List[str]] = {}
    line_re = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*\[(.*?)\]\s*$")

    for raw_line in tasks_md_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue

        m = line_re.match(line)
        if not m:
            continue

        name, inner = m.group(1), m.group(2).strip()
        if not inner:
            defs[name] = []
            continue

        tokens = [t.strip() for t in inner.split(",") if t.strip()]
        codes: List[str] = []
        for tok in tokens:
            tok2 = tok.strip("\"'").strip()  # allow 00, "00", '00'
            if not re.fullmatch(r"\d\d", tok2):
                raise ValueError(
                    f"Bad token '{tok}' in set '{name}'. Expected two digits like 00, 13, 30."
                )
            codes.append(tok2)

        defs[name] = codes

    return defs


def codes_to_items(codes: Sequence[str]) -> List[TaskItem]:
    items: List[TaskItem] = []
    for code in codes:
        obj_i = int(code[0])
        cont_i = int(code[1])
        if not (0 <= obj_i < len(OBJECTS)):
            raise ValueError(f"Object index out of range in code '{code}'. Expected 0..3.")
        if not (0 <= cont_i < len(CONTAINERS)):
            raise ValueError(f"Container index out of range in code '{code}'. Expected 0..3.")
        items.append(TaskItem(obj_i, cont_i))
    return items


def all_items() -> List[TaskItem]:
    return [TaskItem(i, j) for i in range(len(OBJECTS)) for j in range(len(CONTAINERS))]


def unique_preserve_order(items: Iterable[TaskItem]) -> List[TaskItem]:
    seen: set[Tuple[int, int]] = set()
    out: List[TaskItem] = []
    for it in items:
        key = (it.obj_idx, it.container_idx)
        if key in seen:
            continue
        seen.add(key)
        out.append(it)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate one JSON file containing train/eval splits for all sets in tasks.md.")
    ap.add_argument(
        "--out_dir",
        type=str,
        default="src/policies/config",
        help="Folder to write the JSON file into (default: src/policies/config)",
    )
    ap.add_argument(
        "--out_name",
        type=str,
        default=None,
        help="Output filename (default: task_sets.json)",
    )
    ap.add_argument(
        "--sets",
        type=str,
        default=None,
        help="Comma-separated set names to export (default: all sets found in tasks.md)",
    )
    args = ap.parse_args()

    # Always read tasks.md from the repo root (parent of scripts/), so you don't
    # need to pass a path and it works regardless of current working directory.
    repo_root = Path(__file__).resolve().parents[1]
    tasks_md_path = repo_root / "tasks.md"
    defs = parse_set_definitions(tasks_md_path.read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_name = args.out_name if args.out_name is not None else "task_sets.json"
    out_path = out_dir / out_name

    if not defs:
        raise SystemExit(f"No set definitions like 'Name = [00,01]' found in {tasks_md_path}.")

    if args.sets is None:
        set_names = sorted(defs.keys())
    else:
        set_names = [s.strip() for s in args.sets.split(",") if s.strip()]
        missing = [s for s in set_names if s not in defs]
        if missing:
            raise SystemExit(
                f"Set(s) not found in {tasks_md_path}: {missing}. Available: {', '.join(sorted(defs.keys()))}"
            )

    payload: Dict[str, Dict[str, List[str]]] = {}
    all_combos = all_items()

    for set_name in set_names:
        train_items = unique_preserve_order(codes_to_items(defs[set_name]))
        train_keys = {(it.obj_idx, it.container_idx) for it in train_items}
        eval_items = [it for it in all_combos if (it.obj_idx, it.container_idx) not in train_keys]
        payload[set_name] = {
            "train": [it.task_string() for it in train_items],
            "eval": [it.task_string() for it in eval_items],
        }

    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote: {out_path} (sets={len(payload)})")


if __name__ == "__main__":
    main()

