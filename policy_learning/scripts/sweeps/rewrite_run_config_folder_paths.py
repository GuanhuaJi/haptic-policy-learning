#!/usr/bin/env python
"""Rewrite dataset/logging paths for a folder of RunConfig JSON files.

This is useful when moving configs across machines where:
- dataset.data_dir changes
- logging.out_dir (e.g. under "runs/") should point to a different root
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--in_dir", type=str, required=True, help="Folder containing JSON configs to rewrite.")
    p.add_argument("--out_dir", type=str, required=True, help="Output folder to write rewritten JSON configs.")
    p.add_argument(
        "--pattern",
        type=str,
        default="*.json",
        help="Glob pattern within in_dir (non-recursive, sorted).",
    )
    p.add_argument(
        "--dataset-dir",
        type=str,
        default=None,
        help="If set, overwrite cfg.dataset.data_dir with this value.",
    )
    p.add_argument(
        "--runs-dir",
        type=str,
        default=None,
        help=(
            "If set, rewrite cfg.logging.out_dir to live under this directory. "
            "If the old out_dir contains a 'runs/' path segment, the subpath after the last "
            "'runs' segment is preserved."
        ),
    )
    p.add_argument("--dry_run", action="store_true", help="Print changes without writing files.")
    return p


def _json_load(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON: {path}\n{exc}") from exc


def _rewrite_out_dir(old_out_dir: str, runs_dir: str) -> str:
    """Rewrite logging.out_dir to live under runs_dir."""
    old = Path(old_out_dir)
    parts = list(old.parts)
    if "runs" in parts:
        # Preserve subpath after the *last* 'runs' segment.
        last_runs_idx = len(parts) - 1 - parts[::-1].index("runs")
        sub = Path(*parts[last_runs_idx + 1 :]) if last_runs_idx + 1 < len(parts) else Path(old.name)
    else:
        # Best-effort: keep just the leaf directory name.
        sub = Path(old.name)
    return os.fspath(Path(runs_dir) / sub)


def _maybe_set(d: dict[str, Any], keys: list[str], value: Any) -> tuple[bool, Any]:
    """Set nested dict key path if it exists (creates parents if needed)."""
    cur: dict[str, Any] = d
    for k in keys[:-1]:
        nxt = cur.get(k)
        if not isinstance(nxt, dict):
            nxt = {}
            cur[k] = nxt
        cur = nxt
    leaf = keys[-1]
    old = cur.get(leaf, None)
    cur[leaf] = value
    return (old != value), old


def _rewrite_cfg(cfg: Any, *, dataset_dir: str | None, runs_dir: str | None) -> tuple[Any, list[str]]:
    """Return (rewritten_cfg, change_descriptions)."""
    if not isinstance(cfg, dict):
        return cfg, []

    changes: list[str] = []

    if dataset_dir is not None:
        dataset = cfg.get("dataset", None)
        if isinstance(dataset, dict) and "data_dir" in dataset:
            old = dataset.get("data_dir", None)
            if old != dataset_dir:
                dataset["data_dir"] = dataset_dir
                changes.append(f"dataset.data_dir: {old!r} -> {dataset_dir!r}")

    if runs_dir is not None:
        logging = cfg.get("logging", {})
        out_dir = logging.get("out_dir", None) if isinstance(logging, dict) else None
        if isinstance(out_dir, str) and out_dir.strip():
            new_out = _rewrite_out_dir(out_dir, runs_dir=runs_dir)
            if new_out != out_dir:
                _maybe_set(cfg, ["logging", "out_dir"], new_out)
                changes.append(f"logging.out_dir: {out_dir!r} -> {new_out!r}")

    return cfg, changes


def main() -> None:
    args = build_parser().parse_args()
    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    cfg_paths = sorted(in_dir.glob(args.pattern))
    if not cfg_paths:
        raise SystemExit(f"No configs matched {args.pattern!r} in {in_dir}")

    n_changed = 0
    for src in cfg_paths:
        cfg = _json_load(src)
        cfg2, changes = _rewrite_cfg(cfg, dataset_dir=args.dataset_dir, runs_dir=args.runs_dir)
        if changes:
            n_changed += 1
            print(f"[rewrite] {src.name}", flush=True)
            for c in changes:
                print(f"  - {c}", flush=True)
        else:
            print(f"[copy]    {src.name} (no changes)", flush=True)

        dst = out_dir / src.name
        if args.dry_run:
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(json.dumps(cfg2, indent=2, sort_keys=False) + "\n", encoding="utf-8")

    print(f"\nDone. {len(cfg_paths)} files processed, {n_changed} changed.", flush=True)


if __name__ == "__main__":
    main()

