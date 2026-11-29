#!/usr/bin/env python
"""Run a training entrypoint over every JSON config in a folder."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--config_dir", type=str, required=True, help="Folder containing generated configs.")
    p.add_argument(
        "--pattern",
        type=str,
        default="cfg_*.json",
        help="Glob pattern within config_dir (sorted).",
    )
    p.add_argument(
        "--train_script",
        type=str,
        default="scripts/policies/test_robot_flow_trainer_v2.py",
        help="Training entrypoint to invoke.",
    )
    p.add_argument(
        "--python",
        type=str,
        default=sys.executable,
        help="Python executable to use.",
    )
    p.add_argument(
        "--keep_going",
        action="store_true",
        help="Continue to next config even if a run fails.",
    )
    p.add_argument(
        "--skip_if_final_ckpt_exists",
        action="store_true",
        help="Skip if <out_dir>/checkpoints/ckpt_final.pt already exists.",
    )
    p.add_argument("--dry_run", action="store_true", help="Print commands without executing.")
    return p


def _iter_configs(config_dir: Path, pattern: str) -> Iterable[Path]:
    return sorted(config_dir.glob(pattern))


def _read_out_dir(cfg_path: Path) -> Path:
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    out_dir = cfg.get("logging", {}).get("out_dir", None)
    if not isinstance(out_dir, str) or not out_dir.strip():
        raise ValueError(f"Missing logging.out_dir in {cfg_path}")
    return Path(out_dir)


def _tee_process(cmd: list[str], *, log_path: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as f:
        p = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert p.stdout is not None
        for line in p.stdout:
            sys.stdout.write(line)
            f.write(line)
        return int(p.wait())


def main() -> None:
    args = build_parser().parse_args()
    config_dir = Path(args.config_dir)
    configs = list(_iter_configs(config_dir, args.pattern))
    if not configs:
        raise SystemExit(f"No configs matched {args.pattern!r} in {config_dir}")

    failures: list[dict[str, Any]] = []
    for cfg_path in configs:
        out_dir = _read_out_dir(cfg_path)
        ckpt_final = out_dir / "checkpoints" / "ckpt_final.pt"
        if args.skip_if_final_ckpt_exists and ckpt_final.exists():
            print(f"[skip] {cfg_path} (found {ckpt_final})", flush=True)
            continue

        cmd = [args.python, args.train_script, "--config", str(cfg_path)]
        print(f"\n=== {cfg_path.name} ===", flush=True)
        print(" ".join(cmd), flush=True)
        if args.dry_run:
            continue

        rc = _tee_process(cmd, log_path=(out_dir / "train.stdout.log"))
        (out_dir / "run_exit_code.txt").write_text(f"{rc}\n", encoding="utf-8")
        if rc != 0:
            failures.append({"config": str(cfg_path), "exit_code": int(rc)})
            if not args.keep_going:
                break

    if failures:
        print("\nFailures:", flush=True)
        for f in failures:
            print(f"  - {f['config']}: exit_code={f['exit_code']}", flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    main()

